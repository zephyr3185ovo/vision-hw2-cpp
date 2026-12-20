cmake_minimum_required(VERSION 3.16)
project(RoboMasterArmorEKF LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenCV REQUIRED)

add_executable(armor_ekf
    src/main.cpp
    src/armor_detection.cpp
    src/armor_model.cpp
    src/armor_ekf.cpp
    src/tracker.cpp
)

target_include_directories(armor_ekf PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(armor_ekf PRIVATE ${OpenCV_LIBS})

# Convenience targets.  The default `cmake --build build` only compiles the
# C++ executable; these targets run the compiled program.
add_custom_target(check
    COMMAND $<TARGET_FILE:armor_ekf> --check
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    COMMENT "Checking OpenCV environment and submission files"
    VERBATIM
)
add_dependencies(check armor_ekf)

add_custom_target(demo
    COMMAND $<TARGET_FILE:armor_ekf>
            --image ${CMAKE_CURRENT_SOURCE_DIR}/test_images/video0_frame00600.jpg
            --out ${CMAKE_CURRENT_SOURCE_DIR}/results/still_demo.jpg
            --roi 0 300 1440 700
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    COMMENT "Running C++ armor detection on a still test image"
    VERBATIM
)
add_dependencies(demo armor_ekf)

add_custom_target(render
    COMMAND $<TARGET_FILE:armor_ekf>
            --video-dir ${CMAKE_CURRENT_SOURCE_DIR}/test_videos
            --out-dir ${CMAKE_CURRENT_SOURCE_DIR}/results
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    COMMENT "Running C++ armor detection + EKF + visualization"
    VERBATIM
)
add_dependencies(render armor_ekf)
