// satura_regolatore.hpp: closed-loop ramp towards the near saturation of the
// MACHINE.
//
// Why a regulator and not a fixed dose. The creep of before opened a load of
// its own (at most 0.6 of a core out of 24) and the machine did not notice.
// Here the target is the state of the machine: the busy CPU rises linearly from
// the starting load up to the ceiling, or the available memory goes down
// linearly to the floor, in T seconds, whatever the load of the other
// processes. Every second /proc is read and the load corrected.
//
// Two executables use it: the ROS dummy node (degrading_node, modes satura_cpu and
// satura_mem, load INSIDE the process of the dummy node, which the collector
// therefore sees) and satura_ombra (without ROS, the culprit the collector does
// not see). The code is the same, so the ramp is the same.
//
// Safety, first level. Once the ceiling, or one of the soft limits (swap grown,
// temperature), is reached, the rise stops: it is NEAR DEATH. It is held for
// tenuta_s and then everything is released. The second, independent level is
// the guard of run_block.sh, which kills the process with SIGKILL.
//
// The identifiers of this file, the values of motivo and the JSON keys of
// esito_json keep their names: they are read by the dummy node log.

#pragma once

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <glob.h>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace satura
{

struct Parametri
{
  std::string risorsa = "cpu";      // cpu | mem
  double durata_rampa_s = 1800.0;   // T: from the starting load to the ceiling
  double tetto_cpu = 0.85;          // fraction of the machine
  double pavimento_mem_mb = 4096.0; // MemAvailable at the end of the ramp
  double swap_max_mb = 256.0;       // swap growth since the onset
  double temp_max_c = 88.0;         // <=0 switches the limit off; mean of the last minute
  double tenuta_s = 60.0;
  // Seconds over which the CPU of the machine is averaged to judge the
  // ceiling. 1 is the reading of one second (the TIAGo and TIAGo Pro
  // catalogues). In simulation the CPU of Gazebo swings so much that one
  // second at the ceiling could arrive with the mean at 40%: the duty control
  // stays on the reading of one second, only the judgment of the ceiling
  // changes.
  double media_tetto_cpu_s = 1.0;
  int n_thread = 0;                 // 0 = all the online cpus
  double blocco_mb = 64.0;
  double passo_mem_max_mb = 512.0;  // at most per second
};

struct Esito
{
  int64_t onset_ns = 0;
  int64_t quasi_morte_ns = 0;       // 0 = never reached
  std::string motivo;               // tetto | swap | temperatura | fermato
  double partenza = 0.0;            // cpu: fraction; mem: available MB
  double arrivo = 0.0;
  double estremo = 0.0;             // the measured value closest to the ceiling
  double mb_allocati_max = 0.0;
  double duty_max = 0.0;
  bool temp_letta = false;
};

inline int64_t ora_ns()
{
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
           std::chrono::system_clock::now().time_since_epoch()).count();
}

// /proc/stat, "cpu" line: (busy, total) in jiffies.
inline bool leggi_cpu(unsigned long long & occ, unsigned long long & tot)
{
  std::ifstream f("/proc/stat");
  std::string nome;
  unsigned long long u, n, s, idle, io, irq, sirq, steal;
  if (!(f >> nome >> u >> n >> s >> idle >> io >> irq >> sirq >> steal)) return false;
  occ = u + n + s + irq + sirq + steal;
  tot = occ + idle + io;
  return true;
}

// MemAvailable and used swap, in MB.
inline bool leggi_mem(double & disp_mb, double & swap_mb)
{
  std::ifstream f("/proc/meminfo");
  std::string k, unita;
  long v = 0;
  long disp = -1, stot = -1, sfree = -1;
  while (f >> k >> v >> unita) {
    if (k == "MemAvailable:") disp = v;
    else if (k == "SwapTotal:") stot = v;
    else if (k == "SwapFree:") sfree = v;
  }
  if (disp < 0) return false;
  disp_mb = disp / 1024.0;
  swap_mb = (stot >= 0 && sfree >= 0) ? (stot - sfree) / 1024.0 : 0.0;
  return true;
}

// The CPU temperature, in degrees; -1 if there is none. The CPU zones are
// preferred (x86_pkg_temp, cpu, coretemp, k10temp): on the Pro the SSD has
// already worked above its maximum temperature, and a disk zone must not stop
// the CPU ramp. Without CPU zones the highest of all applies.
inline double leggi_temp_c()
{
  double cpu = -1.0, tutte = -1.0;
  glob_t g;
  if (::glob("/sys/class/thermal/thermal_zone*", 0, nullptr, &g) == 0) {
    for (size_t i = 0; i < g.gl_pathc; ++i) {
      const std::string z = g.gl_pathv[i];
      std::ifstream ft(z + "/temp"), fy(z + "/type");
      long milli = 0;
      std::string tipo;
      if (!(ft >> milli) || milli <= 0) continue;
      fy >> tipo;
      const double c = milli / 1000.0;
      tutte = std::max(tutte, c);
      if (tipo.find("x86_pkg") != std::string::npos || tipo.find("cpu") != std::string::npos ||
          tipo.find("coretemp") != std::string::npos || tipo.find("k10temp") != std::string::npos)
        cpu = std::max(cpu, c);
    }
  }
  ::globfree(&g);
  return cpu > 0 ? cpu : tutte;
}

class Regolatore
{
public:
  using Diario = std::function<void(const std::string &)>;

  Regolatore(const Parametri & p, Diario diario) : p_(p), diario_(std::move(diario)) {}
  ~Regolatore() { ferma(); }

  void avvia()
  {
    esito_.onset_ns = ora_ns();
    anello_ = std::thread([this]() { this->corri(); });
  }

  // Stops everything and releases: workers stopped, memory given back.
  void ferma()
  {
    stop_.store(true);
    if (anello_.joinable()) anello_.join();
    rilascia();
  }

  bool finito() const { return finito_.load(); }
  Esito esito() const { std::lock_guard<std::mutex> l(m_); return esito_; }

private:
  void diario(const char * fmt, double a = 0, double b = 0, double c = 0, double d = 0)
  {
    char buf[256];
    std::snprintf(buf, sizeof(buf), fmt, a, b, c, d);
    if (diario_) diario_(buf);
  }

  void avvia_lavoratori(int n)
  {
    for (int i = 0; i < n; ++i) {
      lavoratori_.emplace_back([this]() {
        volatile double acc = 0.0;
        const auto fetta = std::chrono::microseconds(10000);
        while (!stop_lav_.load()) {
          const double d = duty_.load();
          const auto lavoro = std::chrono::microseconds(static_cast<long>(10000 * d));
          const auto fine = std::chrono::steady_clock::now() + lavoro;
          while (std::chrono::steady_clock::now() < fine && !stop_lav_.load()) {
            for (int k = 0; k < 2000; ++k) acc += std::sqrt(static_cast<double>(k));
          }
          std::this_thread::sleep_for(fetta - lavoro);
        }
      });
    }
  }

  void rilascia()
  {
    duty_.store(0.0);
    stop_lav_.store(true);
    for (auto & t : lavoratori_) if (t.joinable()) t.join();
    lavoratori_.clear();
    blocchi_.clear();
    mb_allocati_ = 0.0;
  }

  bool alloca_blocco()
  {
    const size_t n = static_cast<size_t>(p_.blocco_mb * 1024.0 * 1024.0);
    std::unique_ptr<char[]> b(new (std::nothrow) char[n]);
    if (!b) return false;
    // Every page is touched: without it, the kernel does not make it resident
    // and MemAvailable does not go down.
    const long pagina = std::max(4096L, ::sysconf(_SC_PAGESIZE));
    for (size_t i = 0; i < n; i += static_cast<size_t>(pagina)) b[i] = static_cast<char>(i);
    blocchi_.push_back(std::move(b));
    mb_allocati_ += p_.blocco_mb;
    return true;
  }

  void corri()
  {
    const int ncpu = std::max(1L, ::sysconf(_SC_NPROCESSORS_ONLN));
    const int nthr = p_.n_thread > 0 ? p_.n_thread : ncpu;
    unsigned long long occ0 = 0, tot0 = 0;
    leggi_cpu(occ0, tot0);
    double disp0 = 0, swap0 = 0;
    leggi_mem(disp0, swap0);
    // The starting load: the mean of the first second.
    std::this_thread::sleep_for(std::chrono::seconds(1));
    unsigned long long occ1 = 0, tot1 = 0;
    leggi_cpu(occ1, tot1);
    const double cpu0 = tot1 > tot0 ? double(occ1 - occ0) / double(tot1 - tot0) : 0.0;
    occ0 = occ1; tot0 = tot1;
    {
      std::lock_guard<std::mutex> l(m_);
      esito_.partenza = p_.risorsa == "cpu" ? cpu0 : disp0;
      esito_.estremo = esito_.partenza;
    }
    if (p_.risorsa == "cpu") avvia_lavoratori(nthr);
    diario("SATURA start: cpu %.3f available %.0f MB swap %.0f MB threads %.0f",
           cpu0, disp0, swap0, p_.risorsa == "cpu" ? nthr : 0);

    const auto t_inizio = std::chrono::steady_clock::now();
    bool in_tenuta = false;
    auto t_tenuta = t_inizio;
    int ultimo_diario = -10;
    std::vector<double> temp_ultime;
    std::vector<double> cpu_ultime;
    while (!stop_.load()) {
      std::this_thread::sleep_for(std::chrono::seconds(1));
      const double t = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t_inizio).count();
      const double frac = std::min(1.0, t / std::max(1.0, p_.durata_rampa_s));
      leggi_cpu(occ1, tot1);
      const double cpu = tot1 > tot0 ? double(occ1 - occ0) / double(tot1 - tot0) : 0.0;
      occ0 = occ1; tot0 = tot1;
      double disp = 0, swap = 0;
      leggi_mem(disp, swap);
      // The temperature limit looks at the mean of the last minute (60
      // readings, one per second), not at a single reading: on the laptop of
      // the simulation x86_pkg_temp jumps by 15 degrees in a few seconds, and
      // a single reading stopped the ramp on a peak.
      const double temp_ora = leggi_temp_c();
      if (temp_ora > 0) {
        temp_ultime.push_back(temp_ora);
        if (temp_ultime.size() > 60) temp_ultime.erase(temp_ultime.begin());
      }
      double temp = -1.0;
      if (!temp_ultime.empty()) {
        temp = 0.0;
        for (double v : temp_ultime) temp += v;
        temp /= static_cast<double>(temp_ultime.size());
      }

      if (!in_tenuta) {
        std::string motivo;
        // The CPU judged for the ceiling: the mean of the last
        // media_tetto_cpu_s seconds (with 1, the reading of the second).
        cpu_ultime.push_back(cpu);
        const size_t n_cpu = static_cast<size_t>(std::max(1.0, p_.media_tetto_cpu_s));
        if (cpu_ultime.size() > n_cpu) cpu_ultime.erase(cpu_ultime.begin());
        double cpu_tetto = 0.0;
        for (double v : cpu_ultime) cpu_tetto += v;
        cpu_tetto /= static_cast<double>(cpu_ultime.size());
        // The mean is judged only once its window is full: over the first
        // seconds a "mean" of one or two readings would let a single peak of
        // the stack reach the ceiling. With 1 s it is judged at once.
        const bool cpu_piena = cpu_ultime.size() >= n_cpu;
        if (p_.risorsa == "cpu" && ((cpu_piena && cpu_tetto >= p_.tetto_cpu) || frac >= 1.0)) motivo = "tetto";
        if (p_.risorsa == "mem" && (disp <= p_.pavimento_mem_mb || frac >= 1.0)) motivo = "tetto";
        if (swap - swap0 >= p_.swap_max_mb) motivo = "swap";
        // The temperature likewise: only with a whole minute of readings. In
        // the first minute of the ramp the thermal safety is left to the
        // guardian of run_block.sh.
        if (p_.temp_max_c > 0 && temp_ultime.size() >= 60 && temp >= p_.temp_max_c) motivo = "temperatura";
        if (!motivo.empty()) {
          in_tenuta = true;
          t_tenuta = std::chrono::steady_clock::now();
          std::lock_guard<std::mutex> l(m_);
          esito_.quasi_morte_ns = ora_ns();
          esito_.motivo = motivo;
          esito_.arrivo = p_.risorsa == "cpu" ? cpu_tetto : disp;
          char riga[256];
          std::snprintf(riga, sizeof(riga),
                        "SATURA NEAR DEATH at t=%.0f s (%s): cpu %.3f available %.0f MB swap +%.0f MB temp %.1f C",
                        t, motivo.c_str(), cpu, disp, swap - swap0, temp);
          if (diario_) diario_(riga);
        }
      }
      if (in_tenuta) {
        // Hold: nothing rises any more. If a soft limit keeps getting worse it
        // goes down a little; the rest is done by the guard outside.
        if (swap - swap0 >= p_.swap_max_mb && !blocchi_.empty()) {
          blocchi_.pop_back();
          mb_allocati_ -= p_.blocco_mb;
        }
        if (p_.risorsa == "cpu" && cpu > p_.tetto_cpu + 0.03)
          duty_.store(std::max(0.0, duty_.load() - 0.02));
        if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t_tenuta).count()
            >= p_.tenuta_s) break;
      } else if (p_.risorsa == "cpu") {
        const double bersaglio = cpu0 + (p_.tetto_cpu - cpu0) * frac;
        // Proportional correction: one point of error on the machine is worth
        // ncpu/nthr points of duty for each worker.
        const double d = duty_.load() + 0.5 * (bersaglio - cpu) * double(ncpu) / double(nthr);
        duty_.store(std::min(1.0, std::max(0.0, d)));
      } else {
        // The memory does NOT chase MemAvailable: if another process frees a
        // few GB, chasing it would mean allocating as many, and when that one
        // takes them back it ends below the floor (measured on the server:
        // 6.3 GB allocated for a budget of 1). The budget is fixed at
        // the onset, (A0 - F) * fraction of the ramp; the measurement serves
        // only to stop before the floor.
        const double bilancio_mb = (disp0 - p_.pavimento_mem_mb) * frac;
        double passo = 0.0;
        while (mb_allocati_ + p_.blocco_mb <= bilancio_mb &&
               disp - passo - p_.blocco_mb > p_.pavimento_mem_mb &&
               passo < p_.passo_mem_max_mb) {
          if (!alloca_blocco()) break;
          passo += p_.blocco_mb;
        }
      }
      {
        std::lock_guard<std::mutex> l(m_);
        if (p_.risorsa == "cpu") esito_.estremo = std::max(esito_.estremo, cpu);
        else esito_.estremo = std::min(esito_.estremo, disp);
        esito_.mb_allocati_max = std::max(esito_.mb_allocati_max, mb_allocati_);
        esito_.duty_max = std::max(esito_.duty_max, duty_.load());
        esito_.temp_letta = esito_.temp_letta || temp > 0;
      }
      if (static_cast<int>(t) - ultimo_diario >= 10) {
        ultimo_diario = static_cast<int>(t);
        char riga[256];
        std::snprintf(riga, sizeof(riga), "SATURA t=%.0f cpu %.3f available %.0f MB duty %.3f temp %.1f C",
                      t, cpu, disp, duty_.load(), temp);
        if (diario_) diario_(riga);
      }
    }
    if (stop_.load()) {
      std::lock_guard<std::mutex> l(m_);
      if (esito_.quasi_morte_ns == 0) esito_.motivo = "fermato";
    }
    rilascia();
    diario("SATURA released");
    finito_.store(true);
  }

  Parametri p_;
  Diario diario_;
  mutable std::mutex m_;
  Esito esito_;
  std::thread anello_;
  std::vector<std::thread> lavoratori_;
  std::vector<std::unique_ptr<char[]>> blocchi_;
  double mb_allocati_ = 0.0;
  std::atomic<double> duty_{0.0};
  std::atomic<bool> stop_{false};
  std::atomic<bool> stop_lav_{false};
  std::atomic<bool> finito_{false};
};

// A JSON line with the outcome, in the same spirit as the dummy node log.
inline std::string esito_json(const Parametri & p, const Esito & e)
{
  char buf[1024];
  std::snprintf(
    buf, sizeof(buf),
    "{\"risorsa\": \"%s\", \"onset_ns\": %lld, \"quasi_morte_ns\": %lld, "
    "\"quasi_morte_dall_onset_s\": %.1f, \"motivo\": \"%s\", \"partenza\": %.4f, "
    "\"arrivo\": %.4f, \"estremo\": %.4f, \"durata_rampa_s\": %.1f, \"tetto_cpu\": %.3f, "
    "\"pavimento_mem_mb\": %.0f, \"swap_max_mb\": %.0f, \"temp_max_c\": %.1f, "
    "\"temp_letta\": %s, \"tenuta_s\": %.0f, \"mb_allocati_max\": %.0f, \"duty_max\": %.3f, "
    "\"media_tetto_cpu_s\": %.0f}",
    p.risorsa.c_str(), static_cast<long long>(e.onset_ns),
    static_cast<long long>(e.quasi_morte_ns),
    e.quasi_morte_ns ? (e.quasi_morte_ns - e.onset_ns) / 1e9 : -1.0,
    e.motivo.c_str(), e.partenza, e.arrivo, e.estremo, p.durata_rampa_s, p.tetto_cpu,
    p.pavimento_mem_mb, p.swap_max_mb, p.temp_max_c, e.temp_letta ? "true" : "false",
    p.tenuta_s, e.mb_allocati_max, e.duty_max, p.media_tetto_cpu_s);
  return buf;
}

}  // namespace satura
