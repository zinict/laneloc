#include "seg_onnx.hpp"
using namespace std;
using namespace cv;
using namespace dnn;
using namespace Ort;

bool SegOnnx::readModel(const string& modelPath, bool isCuda, int cudaID, bool warmUp){
    if (_batchSize < 1)
    {
        _batchSize = 1;
    }
    try
    {
        if (!checkModelPath(modelPath))
        {
            return false;
        }
        vector<string> availableProviders = GetAvailableProviders();
        auto cudaAvailable = find(availableProviders.begin(), availableProviders.end(), "CUDAExecutionProvider") == availableProviders.end();
        if (isCuda && cudaAvailable)
        {
            cout << "Your ORT build without GPU/CUDA. Change to CPU." << endl;
            cout << "************ Inference device: CPU ************" << endl;
        }
        else if (isCuda && !cudaAvailable)
        {
        #if ORT_API_VERSION < ORT_OLD_VISON
                    OrtCUDAProviderOptions cudaOption;
                    cudaOption.device_id = cudaID;
                    _OrtSessionOptions.AppendExecutionProvider_CUDA(cudaOption);
        #else
                    _OrtStatus = OrtSessionOptionsAppendExecutionProvider_CUDA(_OrtSessionOptions, cudaID);
        #endif
        }
        else
        {
            cout << "************ Inference device: CPU ************" << endl;
        }

        _OrtSessionOptions.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);

        #ifdef _WIN32
                wstring modelPathW(modelPath.begin(), modelPath.end());
                _OrtSession = new Session(_OrtEnv, modelPathW.c_str(), _OrtSessionOptions);
        #else
                _OrtSession = new Session(_OrtEnv, modelPath.c_str(), _OrtSessionOptions);
        #endif

        // input Initialization
        _inputNodesNum = _OrtSession->GetInputCount();

        #if ORT_API_VERSION < ORT_OLD_VISON
                _inputName = _OrtSession->GetInputName(0, _OrtAllocator);
                _inputNodeNames.push_back(_inputName);
        #else
                _inputName = move(_OrtSession->GetInputNameAllocated(0, _OrtAllocator));
                _inputNodeNames.push_back(_inputName.get());
        #endif

        TypeInfo inputTypeInfo = _OrtSession->GetInputTypeInfo(0);
        auto inputTensorInfo = inputTypeInfo.GetTensorTypeAndShapeInfo();
        _inputNodeDataType = inputTensorInfo.GetElementType();
        _inputTensorShape = inputTensorInfo.GetShape();

        if (_inputTensorShape[0] == -1)
        {
            _isDynamicShape = true;
            _inputTensorShape[0] = _batchSize;
        }
        if (_inputTensorShape[2] == -1 || _inputTensorShape[3] == -1)
        {
            _isDynamicShape = true;
            _inputTensorShape[2] = _netHeight;
            _inputTensorShape[3] = _netWidth;
        }

        // Output Initialization
        _outputNodesNum = _OrtSession->GetOutputCount();
        if (_outputNodesNum != 2)
        {
            cout << "This model has " << _outputNodesNum << " outputs, which is not a segmentation model. Please check your model name or path!!!" << endl;
            return false;
        }

        #if ORT_API_VERSION < ORT_OLD_VISON
                _outputName0 = _OrtSession->GetOutputName(0, _OrtAllocator);
                _outputName1 = _OrtSession->GetOutputName(1, _OrtAllocator);
        #else
                _outputName0 = move(_OrtSession->GetOutputNameAllocated(0, _OrtAllocator));
                _outputName1 = move(_OrtSession->GetOutputNameAllocated(1, _OrtAllocator));
        #endif
        TypeInfo typeInfoOutput0(nullptr);
        TypeInfo typeInfoOutput1(nullptr);
        bool flag = false;

        #if ORT_API_VERSION < ORT_OLD_VISON
                flag = strcmp(_outputName0, _outputName1) < 0;
        #else
                flag = strcmp(_outputName0.get(), _outputName1.get()) < 0;
        #endif

        if (flag)
        {
            typeInfoOutput0 = _OrtSession->GetOutputTypeInfo(0);
            typeInfoOutput1 = _OrtSession->GetOutputTypeInfo(1);
            #if ORT_API_VERSION < ORT_OLD_VISON
                        _outputNodeNames.push_back(_outputName0);
                        _outputNodeNames.push_back(_outputName1);
            #else
                        _outputNodeNames.push_back(_outputName0.get());
                        _outputNodeNames.push_back(_outputName1.get());
            #endif
        }
        else
        {
            typeInfoOutput0 = _OrtSession->GetOutputTypeInfo(1);
            typeInfoOutput1 = _OrtSession->GetOutputTypeInfo(0);
            #if ORT_API_VERSION < ORT_OLD_VISON
                        _outputNodeNames.push_back(_outputName1);
                        _outputNodeNames.push_back(_outputName0);
            #else
                        _outputNodeNames.push_back(_outputName1.get());
                        _outputNodeNames.push_back(_outputName0.get());
            #endif
        }

        auto tensorInfoOutput0 = typeInfoOutput0.GetTensorTypeAndShapeInfo();
        _outputNodeDataType = tensorInfoOutput0.GetElementType();
        _outputTensorShape = tensorInfoOutput0.GetShape();
        auto tensorInfoOutput1 = typeInfoOutput1.GetTensorTypeAndShapeInfo();
        if (isCuda && warmUp)
        {
            // draw run
            cout << "Start warming up!!!" << endl;
            size_t inputTensorLength = vectorProduct(_inputTensorShape);
            float* temp = new float[inputTensorLength];
            vector<Value> inputTensors;
            vector<Value> outputTensors;
            inputTensors.push_back(Value::CreateTensor<float>(
                _OrtMemoryInfo, temp, inputTensorLength, _inputTensorShape.data(), _inputTensorShape.size()
            ));
            for (int i = 0; i < 3; ++i)
            {
                outputTensors = _OrtSession->Run(_OrtRunOptions,
                    _inputNodeNames.data(), 
                    inputTensors.data(),
                    _inputNodeNames.size(),
                    _outputNodeNames.data(),
                    _outputNodeNames.size()
                );
            }
            delete[] temp;
        }
    }
    catch (const exception&)
    {
        return false;
    }
}


int SegOnnx::preProcessing(const vector<Mat>& srcImgs, vector<Mat>& outSrcImgs, vector<Vec4d>& params){
    outSrcImgs.clear();
    Size inputSize = Size(_netWidth, _netHeight);
    for (int i = 0; i < srcImgs.size(); ++i)
    {
        Mat tempImg = srcImgs[i];
        Vec4d tempParam = {1, 1, 0, 0};
        if (tempImg.size() != inputSize)
        {
            Mat borderImg;
            letterBox(tempImg, borderImg, tempParam, inputSize, false, false, true, 128);
            outSrcImgs.push_back(borderImg);
            params.push_back(tempParam);
        }
        else
        {
            outSrcImgs.push_back(tempImg);
            params.push_back(tempParam);
        }
    }

    int lackNum = _batchSize - srcImgs.size();
    if (lackNum > 0)
    {
        for (int i = 0; i < lackNum; ++i)
        {
            Mat tempImg = Mat::zeros(inputSize, CV_8UC3);
            Vec4d tempParam = {1, 1, 0, 0};
            outSrcImgs.push_back(tempImg);
            params.push_back(tempParam);
        }
    }
    return 0;
    
}


bool SegOnnx::onnxDetect(Mat& srcImg, vector<OutputSeg>& output){
    vector<Mat> inputData = {srcImg};
    vector<vector<OutputSeg>> tempOutput;
    if (onnxBatchDetect(inputData, tempOutput))
    {
        output = tempOutput[0];
        return true;
    }
    else
    {
        return false;
    }
}


bool SegOnnx::onnxBatchDetect(vector<Mat>& srcImgs, vector<vector<OutputSeg>>& output){
    vector<Vec4d> params;
    vector<Mat> inputImgs;
    Size inputSize(_netWidth, _netHeight);
    
    // Pre-process
    preProcessing(srcImgs, inputImgs, params);
    Mat blob = blobFromImages(inputImgs, 1 / 255.0, inputSize, Scalar(0, 0, 0), true, false);

    size_t inputTensorLength = vectorProduct(_inputTensorShape);
    vector<Value> inputTensors;
    vector<Value> outputTensors;
    inputTensors.push_back(Value::CreateTensor<float>(_OrtMemoryInfo, (float*)blob.data, inputTensorLength, _inputTensorShape.data(), _inputTensorShape.size()));

    outputTensors = _OrtSession->Run(RunOptions(), 
                                        _inputNodeNames.data(), 
                                        inputTensors.data(), 
                                        _inputNodeNames.size(), 
                                        _outputNodeNames.data(), 
                                        _outputNodeNames.size());
    
    // Pose-process
    float* pdata = outputTensors[0].GetTensorMutableData<float>();
    _outputTensorShape = outputTensors[0].GetTensorTypeAndShapeInfo().GetShape();
    _outputMaskTensorShape = outputTensors[1].GetTensorTypeAndShapeInfo().GetShape();
    vector<int> maskProtosShape = {1, (int)_outputMaskTensorShape[1], (int)_outputMaskTensorShape[2], (int)_outputMaskTensorShape[3]};
    int maskProtosLength = vectorProduct(maskProtosShape);
    int64_t oneOutputLength = vectorProduct(_outputTensorShape) / _outputTensorShape[0];
    int netWidth = _outputTensorShape[2];
    int netHeight = _outputTensorShape[1];
    for (int imgIdx = 0; imgIdx < srcImgs.size(); ++imgIdx)
    {
        vector<int> classIds;
        vector<float> confidences;
        vector<Rect> boxes;
        vector<vector<float>> pickedProposals;
        for (int r = 0; r < netHeight; r++)
        {
            float boxScore = pdata[4];
            if (boxScore > _classThreshold)
            {
                Mat scores(1, _className.size(), CV_32FC1, pdata + 5);
                Point classIdPoint;
                double maxClassScore;
                minMaxLoc(scores, 0, &maxClassScore, 0, &classIdPoint);
                if (maxClassScore >= _classThreshold)
                {
                    vector<float> tempProto(pdata + 5 + _className.size(), pdata + netWidth);
                    pickedProposals.push_back(tempProto);
                    float x = (pdata[0] - params[imgIdx][2]) / params[imgIdx][0];
                    float y = (pdata[1] - params[imgIdx][3]) / params[imgIdx][1];
                    float w = pdata[2] / params[imgIdx][0];
                    float h = pdata[3] / params[imgIdx][1];
                    int left = MAX(0, (int)(x - w / 2. + 0.5));
                    int top = MAX(0, (int)(y - h / 2. + 0.5));
                    classIds.push_back(classIdPoint.x);
                    confidences.push_back(maxClassScore * boxScore);
                    boxes.push_back(Rect(left, top, (int)(w + 0.5), (int)(h + 0.5)));
                }
            }
            pdata += netWidth;
        }

    
        // NMS
        vector<int> nmsResult;
        NMSBoxes(boxes, confidences, _classThreshold, _nmsThreshold, nmsResult);
        vector<vector<float>> tempMaskProposals;
        Rect holeImgRect(0, 0, srcImgs[imgIdx].cols, srcImgs[imgIdx].rows);
        vector<OutputSeg> tempOutput;
        for (int i = 0; i < nmsResult.size(); ++i)
        {
            int idx = nmsResult[i];
            OutputSeg result;
            result.id = classIds[idx];
            result.conf = confidences[idx];
            result.box = boxes[idx] & holeImgRect;
            tempMaskProposals.push_back(pickedProposals[idx]);
            tempOutput.push_back(result);
        }

        MaskParams maskParams;
        maskParams.params = params[imgIdx];
        maskParams.srcImageShape = srcImgs[imgIdx].size();
        maskParams.maskThreshold = _maskThreshold;
        maskParams.netHeight = _netHeight;
        maskParams.netWidth = _netWidth;
        Mat maskProtos = Mat(maskProtosShape, CV_32F, outputTensors[1].GetTensorMutableData<float>() + imgIdx * maskProtosLength);
        for (int i = 0; i < tempMaskProposals.size(); ++i)
        {
            if (tempOutput[i].box.height > 0 && tempOutput[i].box.width > 0)
            {
                getMask2(Mat(tempMaskProposals[i]).t(), maskProtos, tempOutput[i], maskParams);
            }
        }
        // Mat maskPorposals;
        // for (int i = 0; i < tempMaskProposals.size(); i++)
        // {
        //     maskPorposals.push_back(Mat(tempMaskProposals[i]).t());
        // }
        // getMask(maskPorposals, maskProtos, tempOutput, maskParams);
        
        output.push_back(tempOutput);
    }

    if (output.size())
    {
        return true;
    }
    else
    {
        return false;
    }
    
}