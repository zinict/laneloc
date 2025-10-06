#ifndef SEG_ONNX_HPP_
#define SEG_ONNX_HPP_

#pragma once
#include<iostream>
#include <memory>
#include<opencv2/opencv.hpp>
#include "utils.hpp"
#include <onnxruntime_cxx_api.h>



class SegOnnx{
    public:
        SegOnnx() :_OrtMemoryInfo(Ort::MemoryInfo::CreateCpu(OrtAllocatorType::OrtDeviceAllocator, OrtMemType::OrtMemTypeCPUOutput)){};
        ~SegOnnx(){};
    public:
        /**
         * @note
         * @brief Read Onnx-model
         * @param[in] modelPath: the path of onnx-model
         * @param[in] isCuda: if true, run onnx-model on GPU, else run it on CPU
         * @param[in] cudaID: if isCuda == true, run onnx-model on cudaID
         * @param[in] warmUp: if isCuda == true, warm-up GPU-model
         */
        bool readModel(const std::string& modelPath, bool isCuda = false, int cudaID = 0, bool warmUp = true);

        /**
         * @note
         * @brief Run Onnx-model
         * @param[in] srcImg: a 3-channels image
         * @param[out] output: detection results of input image
         */
        bool onnxDetect(cv::Mat& srcImg, std::vector<OutputSeg>& output);

        /**
         * @note
         * @brief Run Onnx-model in the form of batch
         * @param[in] srcImgs: a batch of 3-channels image
         * @param[out] output: detection results of input image
         */
        bool onnxBatchDetect(std::vector<cv::Mat>& srcImgs, std::vector<std::vector<OutputSeg>>& output);
    private:
        template <typename T>
        T vectorProduct(const std::vector<T>& v)
        {
            return std::accumulate(v.begin(), v.end(), 1, std::multiplies<T>());
        };
        
        /**
         * @note
         * @brief Pre-process a batch of images with letterBox(Resize&Pad)
         * @param[in] srcImgs: a batch of 3-channels image
         * @param[out] outSrcImgs: a batch of pre-processed 3-channels image
         * @param[out] params: parameters for saving scale ratios and padding margins(dw, dh)
         */
        int preProcessing(const std::vector<cv::Mat>& srcImgs, std::vector<cv::Mat>& outSrcImgs, std::vector<cv::Vec4d>& params);

        const int _netWidth = 640;
        const int _netHeight = 640;
        int _batchSize = 1;
        bool _isDynamicShape = false;

        float _classThreshold = 0.25;
        float _nmsThreshold = 0.45;
        float _maskThreshold = 0.5;

        Ort::Env _OrtEnv = Ort::Env(OrtLoggingLevel::ORT_LOGGING_LEVEL_ERROR, "yolov5-box_seg");
        Ort::SessionOptions _OrtSessionOptions = Ort::SessionOptions();
        Ort::Session* _OrtSession = nullptr;
        Ort::MemoryInfo _OrtMemoryInfo;
        Ort::AllocatorWithDefaultOptions _OrtAllocator;
        Ort::RunOptions _OrtRunOptions{nullptr};
        OrtStatus* _OrtStatus{nullptr};

    #if ORT_API_VERSION < ORT_OLD_VISON
        char* _inputName, * _outputName0, * _outputName1;
    #else
        std::shared_ptr<char> _inputName, _outputName0, _outputName1;
    #endif
        std::vector<char*> _inputNodeNames;
        std::vector<char*> _outputNodeNames;

        size_t _inputNodesNum = 0;
        size_t _outputNodesNum = 0;

        ONNXTensorElementDataType _inputNodeDataType;
        ONNXTensorElementDataType _outputNodeDataType;
        std::vector<int64_t> _inputTensorShape;

        std::vector<int64_t> _outputTensorShape;
        std::vector<int64_t> _outputMaskTensorShape;
    public:
        // std::vector<std::string> _className = {
        //     "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
        //     "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
        //     "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
        //     "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
        //     "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
        //     "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
        //     "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
        //     "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
        //     "hair drier", "toothbrush" };
        std::vector<std::string> _className = {"box"};
};

#endif
