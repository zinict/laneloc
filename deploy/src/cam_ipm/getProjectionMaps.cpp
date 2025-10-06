#include <iostream>
#include <opencv2/opencv.hpp>
#include <string.h>

#include "simple_gui.hpp"
#include "param_settings.hpp"


cv::Mat camMatrix, camDistCoeffs;
cv::Size imgSize;
double camHeight;


void readParamFromYaml(std::string& yamlPath)
{
    cv::FileStorage fs(yamlPath, cv::FileStorage::READ);
    fs["camera_matrix"] >> camMatrix;
    fs["dist_coeffs"] >> camDistCoeffs;
    fs["image_resolution"] >> imgSize;
    fs["camera_install_height"] >> camHeight;
}


int displayImage(string window_title, Mat image){
    cv::imshow(window_title, image);
    while(true){
        int click = cv::getWindowProperty(window_title, WND_PROP_AUTOSIZE);
        if(click < 0)
            return -1;
        
        int key = cv::waitKey(1) & 0xFF;
        if((key == 81) || (key == 113))
            return -1;

        if(key == 13)
            return 1;
    }
}


bool getProjectionMap(cv::Mat& inputImage, cv::Mat newCamMatrix, string& imagePath){
    cv::Mat undistortImage;
    cv::undistort(inputImage, undistortImage, camMatrix, camDistCoeffs, newCamMatrix);

    std::string windowName = "Projection Map";
    PointSelector gui(undistortImage, windowName);
    setting settings;
    std::vector<cv::Point2d> dstPoints;
    dstPoints = settings.project_keypoints;

    std::vector<cv::Point2f> dst;
    for (size_t i = 0; i < int(dstPoints.size()); i++)
    {
        dst.push_back(cv::Point2f(dstPoints[i].x, dstPoints[i].y));
    }

    bool choice = gui.loop();
    if (choice)
    {
        std::vector<cv::Point2f> src;
        for (size_t j = 0; j < int(gui.keypoints.size()); j++)
        {
            src.push_back(cv::Point2f(gui.keypoints[j].x, gui.keypoints[j].y));
            // std::cout << gui.keypoints[j].x << " " << gui.keypoints[j].y << std::endl;
            // std::cout << dst[j].x << " " << dst[j].y << std::endl;
        }

        cv::Mat projecyMatrix = cv::getPerspectiveTransform(src, dst);
        cv::Mat projImage;
        cv::warpPerspective(undistortImage, projImage, projecyMatrix, settings.project_shapes);
        
        int ret;
        ret = displayImage("Bird's View", projImage);

        if (ret)
        {
            cv::imwrite(imagePath + "_proj.png", projImage);
            return true;
        }
        else
        {
            cv::destroyAllWindows();
        }
    }
    return false;
    
    
}


int main()
{
    // Camera Info Initialization
    // ros::Subscriber camInfo_sub = nh.subscribe("/berxel_camera/rgb/camera_info", 1, infoCallback);
    std::string yamlPath = "C:\Users\Z.DESKTOP-F234U4O\Desktop\LaneLoc\deploy\yaml\berxel_100r_1280_params.yaml";
    readParamFromYaml(yamlPath);
    cv::Mat newCamMatrix;

    // Image Initialization
    std::string imagePath = "C:\Users\Z.DESKTOP-F234U4O\Desktop\LaneLoc\deploy\images\berxel_100r_1280.png";
    cv::Mat inputImage;
    inputImage = cv::imread(imagePath, cv::IMREAD_COLOR);
    
    // GUI Initialization
    bool ret = getProjectionMap(inputImage, newCamMatrix, imagePath);
    if(ret)
    {
        std::cout << "Projection Map Generated" << std::endl;
    }
    else
    {
        std::cout << "Projection Map Generation Failed" << std::endl;
    }

}
