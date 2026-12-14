cmake_minimum_required(VERSION 3.16)
project(ros2_trace_agg CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# -O2 and not -O3: the hot path is made of hash table lookups and field accesses, not of vectorisable computation, so -O3 gains nothing and bloats the binary. NO -march=native on purpose: this binary is built on the laptop and runs on the robot, which has another CPU.
set(CMAKE_CXX_FLAGS_RELEASE "-O2 -g")

find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
  pkg_check_modules(BABELTRACE2 babeltrace2)
endif()

add_executable(ros2_trace_agg src/main.cpp)
target_include_directories(ros2_trace_agg PRIVATE src)

if(BABELTRACE2_FOUND)
  target_include_directories(ros2_trace_agg PRIVATE ${BABELTRACE2_INCLUDE_DIRS})
  target_link_libraries(ros2_trace_agg PRIVATE ${BABELTRACE2_LIBRARIES})
  target_link_directories(ros2_trace_agg PRIVATE ${BABELTRACE2_LIBRARY_DIRS})
else()
  # Ubuntu 22.04 and 24.04 install the headers in /usr/include/babeltrace2 without always providing the .pc: fall back on the library name.
  target_link_libraries(ros2_trace_agg PRIVATE babeltrace2)
endif()

# Test of the aggregation core alone, without babeltrace: it runs anywhere, even where LTTng is not installed, and it is the safety net on the rules that get broken when rewriting (end window, truncation towards zero, late events).
enable_testing()
add_executable(test_aggregator tests/test_aggregator.cpp)
target_include_directories(test_aggregator PRIVATE src)
add_test(NAME aggregator COMMAND test_aggregator)

install(TARGETS ros2_trace_agg RUNTIME DESTINATION bin)
