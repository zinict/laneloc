cmake_minimum_required(VERSION 3.0.2)
project(lane_seg)

# Set ONNXRUNTIME_INCLUDE_DIRS and ONNXRUNTIME_LIBS to your own path
set(ONNXRUNTIME_INCLUDE_DIRS /home/jt/onnxruntime-linux-x64-gpu-1.13.1/include)
set(ONNXRUNTIME_LIBS /home/jt/onnxruntime-linux-x64-gpu-1.13.1/lib/libonnxruntime.so
                     /home/jt/onnxruntime-linux-x64-gpu-1.13.1/lib/libonnxruntime_providers_cuda.so
                     /home/jt/onnxruntime-linux-x64-gpu-1.13.1/lib/libonnxruntime_providers_shared.so
                     /home/jt/onnxruntime-linux-x64-gpu-1.13.1/lib/libonnxruntime_providers_tensorrt.so)

# set(OpenCV_DIR /usr/local/opencv455)
find_package(OpenCV 4 REQUIRED)
message(STATUS "OpenCV Headers: \n${OpenCV_INCLUDE_DIRS}\n")
# set(OpenCV_INCLUDE_DIRS /usr/local/opencv455/include/opencv4)
# set(OpenCV_LIBRARIES /usr/local/opencv455/lib)
find_package(catkin REQUIRED COMPONENTS
  cv_bridge
  image_transport
  roscpp
  sensor_msgs
  std_msgs
  tf
  pcl_conversions
  message_generation
)

find_package(PCL REQUIRED COMPONENTS)

catkin_package(
#  INCLUDE_DIRS include
#  LIBRARIES lane_detect
#  CATKIN_DEPENDS cv_bridge image_transport roscpp sensor_msgs std_msgs
#  DEPENDS system_lib
)
file(GLOB_RECURSE cpp_srcs ${PROJECT_SOURCE_DIR}/src/*.cpp ${PROJECT_SOURCE_DIR}/src/*.cu)

include_directories(
# include
  ${catkin_INCLUDE_DIRS}
  ${OpenCV_INCLUDE_DIRS}
  ${PROJECT_SOURCE_DIR}/include 
  ${GST1_INCLUDE_DIRS}
  ${realsense2_INCLUDE_DIRS}
  ${ONNXRUNTIME_INCLUDE_DIRS}
  ${PCL_INCLUDE_DIRS}
)

add_executable(main main.cpp ${cpp_srcs})
target_link_libraries(main
  ${catkin_LIBRARIES} 
  ${OpenCV_LIBS} 
  ${PROJECT_SOURCE_DIR}/include 
  ${GST1_LIBRARIES}
  ${realsense2_LIBRARY}
  ${ONNXRUNTIME_LIBS}
  ${PCL_LIBRARIES}
)