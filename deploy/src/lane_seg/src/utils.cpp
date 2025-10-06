#pragma once
#include "utils.hpp"
using namespace cv;
using namespace std;


bool checkModelPath(string modelPath){
    if (0 != access(modelPath.c_str(), 0))
    {
        cout << "Model path does not exists, please check " << modelPath << endl;
        return false;
    }
    return true;

}


bool checkParams(int netWidth, int netHeight, const int* netStride, int strideSize){
    if (netWidth % netStride[strideSize - 1] != 0 || netHeight % netStride[strideSize - 1] != 0)
    {
        cout << "Error:_netWidth and _netHeight must be multiple of max stride " << netStride[strideSize - 1] << "!" << endl;
        return false;
    }
    return true;
    
}


void plotResult(Mat& img, vector<OutputSeg> result, vector<string> className, vector<Scalar> color){
    Mat mask = img.clone();
    for (int i = 0; i < result.size(); i++)
    {
        int left, top;
        left = result[i].box.x;
        top = result[i].box.y;
        rectangle(img, result[i].box, color[result[i].id], 2, 8);
        mask(result[i].box).setTo(color[result[i].id], result[i].boxMask);
        string label = className[result[i].id] + ":" + to_string(result[i].conf);
        int baseLine;
        Size labelSize = getTextSize(label, FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseLine);
        top = max(top, labelSize.height);
        putText(img, label, Point(left, top), FONT_HERSHEY_SIMPLEX, 1, color[result[i].id], 2);
    }
    addWeighted(img, 0.5, mask, 0.5, 0, img);
    imshow("1", img);
    waitKey(1000);
    destroyAllWindows();
}


void letterBox(const Mat& img, Mat& outImg, 
    Vec4d& params, // [ratio_x, ratio_y, dw, dh]
    const Size& newShape,
    const Scalar& color,
    bool autoShape,
    bool scaleFIll,
    bool scaleUp,
    int stride){
        if (false)
        {
            int maxLen = MAX(img.rows, img.cols);
            outImg = Mat::zeros(Size(maxLen, maxLen), CV_8UC3);
            img.copyTo(outImg(Rect(0, 0, img.cols, img.rows)));
            params[0] = 1;
            params[1] = 1;
            params[2] = 0;
            params[3] = 0;
        }

        // Resize and pad image while meeting stride-multiple constraints
        Size shape = img.size();
        //Scale ratio (new / old)
        float r = std::min((float)newShape.height / (float)shape.height, 
                            (float)newShape.width / (float)shape.width);
        if (!scaleUp)
        {
            r = std::min(r, 1.0f);
        }

        // Compute padding
        float ratio[2]{r, r};
        int newUnpad[2]{
            (int)std::round(shape.width * r), (int)std::round(shape.height * r)
        };
        auto dw = newShape.width - newUnpad[0];
        auto dh = newShape.height - newUnpad[1];
        if (autoShape)
        {
            dw = (float)((int)dw % stride);
            dh = (float)((int)dh % stride);
        }
        else if (scaleFIll)
        {
            dw = 0.0f;
            dh = 0.0f;
            newUnpad[0] = newShape.width;
            newUnpad[1] = newShape.height;
            ratio[0] = (float)newShape.width / (float)shape.width;
            ratio[1] = (float)newShape.height / (float)shape.height;
        }

        dw /= 2.0f;  // divide padding into 2 sides
        dh /= 2.0f;
        
        if (shape.width != newUnpad[0] && shape.height != newUnpad[1])
        {
            resize(img, outImg, Size(newUnpad[0], newUnpad[1]));
        }
        else
        {
            outImg = img.clone();
        }
        int top = int(round(dh - 0.1f));
        int bottom = int(round(dh + 0.1f));
        int left = int(round(dw - 0.1f));
        int right = int(round(dw + 0.1f));
        copyMakeBorder(outImg, outImg, top, bottom, left, right, BORDER_CONSTANT, color);
        params[0] = ratio[0];
        params[1] = ratio[1];
        params[2] = left;
        params[3] = top;
        
        
    }

void getMask(const Mat& maskProposals, const Mat& maskProtos, std::vector<OutputSeg>& output, const MaskParams& maskParams){
    int netWidth = maskParams.netWidth;
    int netHeight = maskParams.netHeight;
    int segChannels = maskProtos.size[1];
    int segHeight = maskProtos.size[2];
    int segWidth= maskProtos.size[3];
    float maskThreshold = maskParams.maskThreshold;
    Vec4f params = maskParams.params;
    Size srcImgShape = maskParams.srcImageShape;

    Mat protos = maskProtos.reshape(0, {segChannels, segWidth * segHeight});
    
    Mat matMulRes = (maskProposals * protos).t();
    Mat masks = matMulRes.reshape(output.size(), {segWidth, segHeight});
    vector<Mat> maskChannels;
    split(masks, maskChannels);
    for (int i = 0; i < output.size(); i++)
    {
        Mat dest, mask;
        // sigmoid
        exp(-maskChannels[i], dest);
        dest = 1.0 / (1.0 + dest);

        Rect roi(int(params[2] / netWidth * segWidth), int(params[3] / netHeight * segHeight), int(segWidth - params[2] / 2), int(segHeight - params[3] / 2));
        dest = dest(roi);
        resize(dest, mask, srcImgShape, INTER_NEAREST);

        // crop
        Rect tempRect = output[i].box;
        mask = mask(tempRect) > maskThreshold;
        output[i].boxMask = mask;
    }
    
}


void getMask2(const Mat& maskProposals, const Mat& maskProtos, OutputSeg& output, const MaskParams& maskParams){
    int netWidth = maskParams.netWidth;
    int netHeight = maskParams.netHeight;
    int segChannels = maskProtos.size[1];
    int segHeight = maskProtos.size[2];
    int segWidth= maskProtos.size[3];
    float maskThreshold = maskParams.maskThreshold;
    Vec4f params = maskParams.params;
    Size srcImgShape = maskParams.srcImageShape;

    Rect tempRect = output.box;
    int rangX = floor((tempRect.x * params[0] + params[2]) / netWidth * segWidth);
    int rangY = floor((tempRect.y * params[1] + params[3]) / netHeight * segHeight);
    int rangW = ceil(((tempRect.x + tempRect.width) * params[0] + params[2]) / netWidth * segWidth) - rangX;
    int rangH = ceil(((tempRect.y + tempRect.height) * params[1] + params[3]) / netHeight * segHeight) - rangY;

    rangW = MAX(rangW, 1);
    rangH = MAX(rangH, 1);
    if (rangX + rangW > segWidth)
    {
        if (segWidth - rangX > 0)
        {
            rangW = segWidth - rangX;
        }
        else
        {
            rangX -= 1;
        }
    }
    if (rangY + rangH > segHeight)
    {
        if (segHeight - rangY > 0)
        {
            rangH = segHeight - rangY;
        }
        else
        {
            rangY -= 1;
        }
    }
    // crop
    std::vector<Range> roi_rangs;
    roi_rangs.push_back(Range(0, 1));
    roi_rangs.push_back(Range::all());
    roi_rangs.push_back(Range(rangY, rangH + rangY));
    roi_rangs.push_back(Range(rangX, rangW + rangX));

    Mat tempMaskProtos = maskProtos(roi_rangs).clone();
    Mat protos = tempMaskProtos.reshape(0, {segChannels, rangW * rangH});
    Mat matMulRes = (maskProposals * protos).t();
    Mat masksFeature = matMulRes.reshape(1, {rangH, rangW});
    Mat dest, mask;

    // sigmoid
    exp(-masksFeature, dest);
    dest = 1.0 / (1.0 + dest);

    int left = floor((netWidth / segWidth * rangX - params[2]) / params[0]);
    int top = floor((netHeight / segHeight * rangY - params[3]) / params[1]);
    int width = ceil(netWidth / segWidth * rangW / params[0]);
    int height = ceil(netHeight / segHeight * rangH / params[1]);

    resize(dest, mask, Size(width, height), INTER_NEAREST);
    Rect maskRect = tempRect - Point(left, top);
    maskRect &= Rect(0, 0, width, height);
    mask = mask(maskRect) > maskThreshold;
    output.boxMask = mask;
    
}