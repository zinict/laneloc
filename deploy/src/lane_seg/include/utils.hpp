#ifndef UTILS_HPP_
#define UTILS_HPP_

#pragma once
#include<iostream>
#include<numeric>
#include<opencv2/opencv.hpp>
#include<unistd.h>
#define YOLO_P6 false
#define ORT_OLD_VISION 12


/**
 * @note
 * @brief Data structure for saving segmentation results
 * @param id: class-id
 * @param conf: confidence
 * @param box: rectangle boxes
 * @param boxMask: mask in each rectangle box
 */
struct OutputSeg{
    int id;
    float conf;
    cv::Rect box;
    cv::Mat boxMask;
};

/**
 * @note
 * @brief Data structure for saving segmentation parameters
 * @param netWidth: width of net input
 * @param netHeight: height of net input
 * @param maskThreshold: threshold for filtering low-confidence mask
 * @param srcImageShape: size of source images
 * @param params: parameters for saving scale ratios and padding margins(dw, dh)
 */
struct MaskParams{
    int netWidth = 640;
    int netHeight = 640;
    float maskThreshold = 0.5;
    cv::Size srcImageShape;
    cv::Vec4d params;
};

/**
 * @note
 * @brief Check whether the model path exists or not
 * @param[in] modelPath: the path of onnx-model
 */
bool checkModelPath(std::string modelPath);

/**
 * @note
 * @brief Check whether net input cannot be devided by stride
 * @param[in] netWidth: width of net input
 * @param[in] netHeight: height of net input
 * @param[in] netStride
 * @param[in] strideSize
 */
bool checkParams(int netWidth, int netHeight, const int* netStride, int strideSize);

/**
 * @note
 * @brief Plot segmentation results on image
 * @param[in] img: input image for plotting resuls
 * @param[in] result: model outputs with class-id, conference, rectangle boxes and mask in each rectangle box
 * @param[in] className: name of all classes
 * @param[in] color: colors for each class
 */
void plotResult(cv::Mat& img, std::vector<OutputSeg> result, std::vector<std::string> className, std::vector<cv::Scalar> color);

/**
 * @note
 * @brief pre-process image with scale-ratio and padding
 * @param[in] img: input image
 * @param[out] outImg: scaled and padded image
 * @param[out] params: parameters for saving scale ratios and padding margins(dw, dh)
 * @param[in] newShape: new shape of image
 * @param[in] color: color for padding borders
 * @param[in] autoShape
 * @param[in] scaleFIll
 * @param[in] scaleUp
 * @param[in] stride: down-sample ratio of the whole model
 */
void letterBox(const cv::Mat& img, cv::Mat& outImg, 
    cv::Vec4d& params, // [ratio_x, ratio_y, dw, dh]
    const cv::Size& newShape = cv::Size(640, 640),
    const cv::Scalar& color = cv::Scalar(114, 114, 114),
    bool autoShape = false,
    bool scaleFIll = false,
    bool scaleUp = true,
    int stride = 32);

/**
 * @note
 * @brief functions for obtaining masks
 * @param[in] maskProposals: input image
 * @param[in] maskProtos: equals to output image of model
 * @param[inout] output: vector for saving OutputSeg
 * @param[in] maskParams: vector for saving MaskParams
 */
void getMask(const cv::Mat& maskProposals, const cv::Mat& maskProtos, std::vector<OutputSeg>& output, const MaskParams& maskParams);

/**
 * @note
 * @brief functions for obtaining masks
 * @param[in] maskProposals: input image
 * @param[in] maskProtos: equals to output image of model
 * @param[inout] output: vector for saving OutputSeg
 * @param[in] maskParams: vector for saving MaskParams
 */
void getMask2(const cv::Mat& maskProposals, const cv::Mat& maskProtos, OutputSeg& output, const MaskParams& maskParams);

#endif
