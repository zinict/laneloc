cmake_minimum_required(VERSION 3.0.2)
project(cam_ipm)

# set(OpenCV_DIR /usr/local/opencv455)
find_package(OpenCV 4 REQUIRED)
message(STATUS "OpenCV Headers: \n${OpenCV_INCLUDE_DIRS}\n")
find_package(catkin REQUIRED COMPONENTS
  cv_bridge
  image_transport
  roscpp
  sensor_msgs
  std_msgs
  tf
  message_generation
)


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
)

add_executable(getProjectionMaps getProjectionMaps.cpp ${cpp_srcs})
target_link_libraries(getProjectionMaps
  ${catkin_LIBRARIES} 
  ${OpenCV_LIBS} 
  ${PROJECT_SOURCE_DIR}/include 
  ${GST1_LIBRARIES}
)