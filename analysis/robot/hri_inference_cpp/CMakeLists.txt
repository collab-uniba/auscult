cmake_minimum_required(VERSION 3.8)
project(hri_inference_cpp)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -O2)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)

# Embedded Python interpreter: the Development.Embed variant is needed, not only
# the headers, otherwise -lpython3.x is missing at link time.
find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Embed)

add_executable(hri_inference_node src/hri_inference_node.cpp)
ament_target_dependencies(hri_inference_node rclcpp sensor_msgs std_msgs)
target_link_libraries(hri_inference_node Python3::Python)

install(TARGETS hri_inference_node DESTINATION lib/${PROJECT_NAME})
ament_package()
