#ifndef param_settings_HPP
#define param_settings_HPP


#include <map>
#include<string>
#include<iostream>
#include <opencv2/opencv.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/imgproc/imgproc.hpp>

// using namespace std;
// using namespace cv;

class setting{
 
    public:
        //(shift_width, shift_height): how far away the birdview looks outside
        //of the calibration pattern in horizontal and vertical directions
        int shift_w = 200;
        int shift_h = 200;

        std::vector<cv::Point2d>project_keypoints{{
            cv::Point2d(shift_w + 200, shift_h + 300),
            cv::Point2d(shift_w + 680, shift_h + 300),
            cv::Point2d(shift_w + 320, shift_h + 540),
            cv::Point2d(shift_w + 560, shift_h + 540)
        }};

        //size of the gap between the calibration pattern and the car
        //in horizontal and vertical directions
        // int inn_shift_w = 6;
        // int inn_shift_h = 57;

        //total width/height of the stitched image
        int total_w = 1280;
        int total_h = 800;

        cv::Size project_shapes = Size(total_w,total_h);

};
#endif


