cmake_minimum_required(VERSION 3.8)
project(degrading_node_cpp)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic -O2)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)

add_executable(degrading_node src/degrading_node.cpp)
ament_target_dependencies(degrading_node rclcpp std_msgs)
target_link_libraries(degrading_node pthread)

# satura_ombra: the near saturation from a process OUTSIDE ROS, without
# ROS dependencies
add_executable(satura_ombra src/satura_ombra.cpp)
target_link_libraries(satura_ombra pthread)

install(TARGETS degrading_node satura_ombra DESTINATION lib/${PROJECT_NAME})
ament_package()
