#ifndef SIMPLE_GUI_HPP
#define SIMPLE_GUI_HPP

#include <iostream>
#include <opencv2/opencv.hpp>
#include <string.h>
using namespace cv;
using namespace std;


class PointSelector{
    
    public:
        
        PointSelector(Mat image_, string title_);
        vector<Point2d> keypoints;
        void draw_image();
        bool loop();
        void on_mouse_internal(int event, int x, int y);
        static void onclick(int event, int x, int y, int, void* );
        // Mat create_mask_from_pixels(vector<Point2d> _pixels, Size image_shape);
        // Mat draw_mask_on_image(Mat& img, Mat _mask);
    
    private:    
        string title;
        Mat image;
        
}; 
#endif