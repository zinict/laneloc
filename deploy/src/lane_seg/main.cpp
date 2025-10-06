#include <iostream>
#include <fstream>
#include <math.h>
#include <time.h>

#include <opencv2/opencv.hpp>

#include <Eigen/Dense>

#include <ros/ros.h>
#include <sensor_msgs/Image.h>
#include <image_transport/image_transport.h>
#include <cv_bridge/cv_bridge.h>

#include <pcl/PCLPointCloud2.h>
#include <pcl_conversions/pcl_conversions.h>

#include "seg_onnx.hpp"


cv::Mat sourceImage, camMatrix, camDistCoeffs, camProjMatrix;
cv::Mat outputImage;
std::string resolutionRatio;
cv::Size imgSize;
double camHeight;
pcl::PointCloud<pcl::PointXYZ>::Ptr cloudLane(new pcl::PointCloud<pcl::PointXYZ> ());
cv::Mat undistortSourceImage;


void colorCallback(const sensor_msgs::ImageConstPtr& msg){
    cv_bridge::CvImageConstPtr cv_ptr;
    try {
      cv_ptr = cv_bridge::toCvShare(msg, sensor_msgs::image_encodings::BGR8);
    } catch (cv_bridge::Exception& e) {
      ROS_ERROR_STREAM("cv_bridge exception: " << e.what());
      return;
    }
	cv_ptr->image.copyTo(sourceImage);
}

void infoCallback(const sensor_msgs::CameraInfoConstPtr& camInfo_msg) {
    cv::Mat msg_cameraMatrix(3, 3, CV_64FC1, (void *) camInfo_msg->K.data());
    msg_cameraMatrix.copyTo(camMatrix);

    cv::Mat msg_distCoeffs(1, 5, CV_64FC1, (void *) camInfo_msg->D.data());
    msg_distCoeffs.copyTo(camDistCoeffs);

    cv::Mat msg_projectionMatrix(3, 4, CV_64FC1, (void *) camInfo_msg->P.data());
    cv::Mat HomoList = (cv::Mat_<double>(1,4) << 0,0,0,1);
    vconcat(msg_projectionMatrix, HomoList, msg_projectionMatrix);
    msg_projectionMatrix.copyTo(camProjMatrix);

    resolutionRatio = std::to_string(camInfo_msg->width) + "*" + std::to_string(camInfo_msg->height);
}


cv::Mat approxPoly(std::vector<OutputSeg>& result, cv::Mat& funcInputImg, int channel){
    cv::Mat mask = cv::Mat::zeros(sourceImage.size(), CV_8UC1);
    if (result.size() > 0)
    {
        for (size_t i = 0; i < result.size(); i++)
        {
            mask(result[i].box).setTo(cv::Scalar(255), result[i].boxMask);
        }
    }

    cv::Mat binary;
    std::vector<std::vector<cv::Point>> contours;
    std::vector<cv::Vec4i> hierachy;
    cv::threshold(mask, binary, 128, 255, cv::THRESH_BINARY);
    cv::findContours(binary, contours, hierachy, cv::RETR_TREE, CV_CHAIN_APPROX_SIMPLE, cv::Point(-1,-1));
    std::vector<std::vector<cv::Point>> approxContours(contours.size());
    for (size_t i = 0; i < contours.size(); ++i)
    {
        cv::approxPolyDP(contours[i], approxContours[i], 5, true);
    }
    if (channel == 1)
    {
        cv::fillPoly(funcInputImg, approxContours, cv::Scalar(255, 0, 0));
    }
    else
    {
        cv::fillPoly(funcInputImg, approxContours, cv::Scalar(255));
    }
    return funcInputImg;
    
}


void laneLoc(cv::Mat& outputImage, SegOnnx& segInferenceOnnx, std::vector<OutputSeg>& result)
{
    // Model Inference
    double start_time = (double)cv::getTickCount();
    if (segInferenceOnnx.onnxDetect(undistortSourceImage, result))
    {
        std::cout << "Detect success!" << std::endl;
    }

    double inference_time = (double)cv::getTickCount();
    double fps = cv::getTickFrequency() / (inference_time - start_time);
    double inference_spend_time = (inference_time - start_time) / cv::getTickFrequency();
    std::string FPS = "FPS:" + cv::format("%.2f", fps) + "  spend time:" + cv::format("%.2f", inference_spend_time * 1000) + "ms";
    std::cout << FPS << std::endl;

    // Visualize
    // if (result.size() > 0)
    // {
    //     for (size_t i = 0; i < result.size(); i++)
    //     {
    //         outputImage(result[i].box).setTo(cv::Scalar(255, 0, 0), result[i].boxMask);
    //     }
    // }


    outputImage = approxPoly(result, outputImage, 3);

}


void readParamFromYaml(std::string& yamlPath)
{
    cv::FileStorage fs(yamlPath, cv::FileStorage::READ);
    fs["camera_matrix"] >> camMatrix;
    fs["dist_coeffs"] >> camDistCoeffs;
    fs["image_resolution"] >> imgSize;
    fs["camera_install_height"] >> camHeight;
}


void pointCloudFromLane(std::vector<OutputSeg>& result)
{
    cv::Mat mask_approx = cv::Mat::zeros(sourceImage.size(), CV_8UC1);
    mask_approx = approxPoly(result, mask_approx, 3);

    // Convert From 2D to 3D According to MaskBox
    if (result.size() > 0)
    {
        for (size_t i = 0; i < result.size(); i++)
        {
            for (size_t h = result[i].box.y; h < result[i].box.y + result[i].box.height; h++)
            {
                const uchar *p = mask_approx.ptr<uchar>(h);
                for (size_t w = result[i].box.x; w < result[i].box.x + result[i].box.width; w++)
                {
                    if (p[w] == 255)  // Target pixel
                    {
                        pcl::PointXYZ pointLane;
                        pointLane.y = camHeight;
                        pointLane.z = camHeight * camMatrix.at<float>(1, 1) / (h - camMatrix.at<float>(1, 2));
                        pointLane.x = (camMatrix.at<float>(0, 2) - w) * pointLane.z / camMatrix.at<float>(0, 0);
                        cloudLane->push_back(pointLane);
                    }
                }
            }
        }
    }
    
    
}



int main(int argc, char** argv)
{
    ros::init(argc, argv, "lane_detection");
    ros::NodeHandle nh("~");

    // Subsriber Initialization
    ros::Subscriber sourceImage_sub = nh.subscribe("/berxel_camera/rgb/rgb_raw", 1, colorCallback);
    // Publisher Initialization
    ros::Publisher outputImage_pub = nh.advertise<sensor_msgs::Image>("/outputImage_pub", 10);
    ros::Publisher outputCloud_pub = nh.advertise<sensor_msgs::PointCloud2>("/outputCloud_pub", 10);

    // Model Initialization
    SegOnnx segInferenceOnnx;
    std::string modelPath = "/home/jt/LaneLoc/deploy/src/lane_seg/models/n.onnx";
    bool isCuda = true;
    if (segInferenceOnnx.readModel(modelPath, isCuda))
    {
        ROS_INFO("Read net ok!");
    }

    // Camera Info Initialization
    // ros::Subscriber camInfo_sub = nh.subscribe("/berxel_camera/rgb/camera_info", 1, infoCallback);
    std::string yamlPath = "/home/jt/LaneLoc/deploy/yaml/berxel_100r_1280_params.yaml";
    readParamFromYaml(yamlPath);

    // Detect Lane Lines
    int img_key = 0;
    std::vector<OutputSeg> result;
    while(nh.ok() && (img_key != 27))
    {
        ros::spinOnce();
        if(sourceImage.empty())
        {
            ROS_INFO_STREAM_ONCE("No image!");
			continue;
        }
        else
        {
            cv::undistort(sourceImage, undistortSourceImage, camMatrix, camDistCoeffs);
            undistortSourceImage.copyTo(outputImage);

            laneLoc(outputImage, segInferenceOnnx, result);
            pointCloudFromLane(result);

            /****************Publish****************/
            // Image
            cv_bridge::CvImage outputImage_;
            outputImage_.image = outputImage;
            outputImage_.encoding = "bgr8";
            auto msg = outputImage_.toImageMsg();
            outputImage_pub.publish(msg);
            // Cloud
            sensor_msgs::PointCloud2 cloudLane_;
            pcl::toROSMsg(*cloudLane, cloudLane_);
            cloudLane_.header.stamp = ros::Time::now();
            cloudLane_.header.frame_id = "camera_optical_frame";
            outputCloud_pub.publish(cloudLane_);
            
            /****************Clear******************/
            sourceImage.release();
            outputImage.release();
            cloudLane->clear();
            result.clear();
        }
        
        
    }
}