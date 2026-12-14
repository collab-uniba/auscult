// satura_ombra.cpp: the near saturation of the machine from a process OUTSIDE
// ROS (types satura_cpu_ombra and satura_mem_ombra).
//
// It is the culprit the collector does not see: no node, no callback, no row
// in the aggregate. What remains are the effects, that is the machine metrics
// and the latencies of the real nodes. It serves so that a model cannot learn
// the name of the dummy node instead of the fault, like the twins on the real node.
//
// Time structure of the dummy node: --attesa-s seconds idle, then the ramp of the
// regulator, the hold, the release, and --coda-s seconds idle before exiting.
// The log (--log-file) has the schema of the degrading_node one, with
// start_ns at the onset and end_ns at near death.
//
// Exit: 0 if the ramp reached near death, 3 if not (it did not bite), 2 for
// wrong arguments. The command-line options, the JSON keys of the log and the
// identifiers of this file keep their names.

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <thread>

#include "satura_regolatore.hpp"

namespace
{
std::atomic<bool> g_stop{false};
void al_segnale(int) { g_stop.store(true); }

void dormi(double s)
{
  const auto fine = std::chrono::steady_clock::now() + std::chrono::duration<double>(s);
  while (!g_stop.load() && std::chrono::steady_clock::now() < fine)
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
}
}  // namespace

int main(int argc, char ** argv)
{
  satura::Parametri p;
  double attesa_s = 0.0, coda_s = 0.0;
  std::string log_file;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&](double & d) { if (i + 1 < argc) d = std::atof(argv[++i]); };
    if (a == "--risorsa" && i + 1 < argc) p.risorsa = argv[++i];
    else if (a == "--attesa-s") next(attesa_s);
    else if (a == "--rampa-s") next(p.durata_rampa_s);
    else if (a == "--coda-s") next(coda_s);
    else if (a == "--tetto-cpu") next(p.tetto_cpu);
    else if (a == "--pavimento-mem-mb") next(p.pavimento_mem_mb);
    else if (a == "--swap-max-mb") next(p.swap_max_mb);
    else if (a == "--temp-max-c") next(p.temp_max_c);
    else if (a == "--tenuta-s") next(p.tenuta_s);
    else if (a == "--media-tetto-cpu-s") next(p.media_tetto_cpu_s);
    else if (a == "--n-thread" && i + 1 < argc) p.n_thread = std::atoi(argv[++i]);
    else if (a == "--blocco-mb") next(p.blocco_mb);
    else if (a == "--log-file" && i + 1 < argc) log_file = argv[++i];
    else {
      std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
      return 2;
    }
  }
  if (p.risorsa != "cpu" && p.risorsa != "mem") {
    std::fprintf(stderr, "--risorsa cpu|mem, not %s\n", p.risorsa.c_str());
    return 2;
  }
  std::signal(SIGINT, al_segnale);
  std::signal(SIGTERM, al_segnale);

  std::printf("satura_ombra resource=%s wait=%.0fs ramp=%.0fs tail=%.0fs\n",
              p.risorsa.c_str(), attesa_s, p.durata_rampa_s, coda_s);
  std::fflush(stdout);
  dormi(attesa_s);

  satura::Esito e;
  {
    satura::Regolatore r(p, [](const std::string & s) {
      std::printf("%s\n", s.c_str());
      std::fflush(stdout);
    });
    r.avvia();
    while (!g_stop.load() && !r.finito())
      std::this_thread::sleep_for(std::chrono::milliseconds(200));
    r.ferma();
    e = r.esito();
  }
  const int64_t fine_ns = satura::ora_ns();
  std::printf("QUASI_MORTE %s\n", satura::esito_json(p, e).c_str());
  std::fflush(stdout);

  if (!log_file.empty()) {
    std::ofstream f(log_file);
    f << "{\n  \"anomalies\": [\n    {\n";
    f << "      \"anomaly_type\": \"satura_" << p.risorsa << "_ombra\",\n";
    f << "      \"process_name\": \"satura_ombra\",\n";
    f << "      \"pid\": " << ::getpid() << ",\n";
    f << "      \"start_ns\": " << e.onset_ns << ",\n";
    f << "      \"end_ns\": " << (e.quasi_morte_ns ? e.quasi_morte_ns : fine_ns) << ",\n";
    f << "      \"rilascio_ns\": " << fine_ns << ",\n";
    f << "      \"meccanismo\": \"satura_" << p.risorsa << "_ombra\",\n";
    f << "      \"meccanismo_effettivo\": \"satura_" << p.risorsa << "_ombra\",\n";
    f << "      \"ripiego\": \"\",\n";
    f << "      \"efficacia\": \"" << (e.quasi_morte_ns ? "morde" : "non_morde") << "\",\n";
    f << "      \"saturazione\": " << satura::esito_json(p, e) << "\n";
    f << "    }\n  ]\n}\n";
  }
  dormi(coda_s);
  return e.quasi_morte_ns ? 0 : 3;
}
