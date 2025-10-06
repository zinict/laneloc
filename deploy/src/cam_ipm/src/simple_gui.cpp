#include "simple_gui.hpp"
#include <sstream>

PointSelector::PointSelector(Mat image_, string title_){
    this->image = image_;
    this->title = title_;
    keypoints.clear();
}

void PointSelector::draw_image(){
    Mat new_image;
    this->image.copyTo(new_image);
    vector<Point2d> temp_keypoints = keypoints;
    for(int i=0; i< int (keypoints.size()); i++){
        circle(new_image, keypoints[i], 6, (0,0,255), -1);
        stringstream s;
        s << i;
        string out_s = s.str();
        temp_keypoints[i].y -=15;
        putText(new_image, out_s, keypoints[i], FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2);
    }

    // if(int(keypoints.size()) == 2){
    //     line(new_image, keypoints[0], keypoints[1], (0,0,255), 2);
    // }

    // if(int(keypoints.size()) > 2){
    //     line(new_image, keypoints[1], keypoints[2], (0,0,255), 2);
    //     line(new_image, keypoints[2], keypoints[3], (0,0,255), 2);
        //Mat mask;
        //mask = create_mask_from_pixels(this->keypoints, this->image.size());
        //new_image = draw_mask_on_image(new_image, mask);
    // }
    imshow(this->title, new_image);
}

void PointSelector::on_mouse_internal(int event, int x, int y){
    if(event == EVENT_LBUTTONDOWN){
        cout << "click (" << x << "," << y << ")" << endl;
        keypoints.push_back(Point2d(x,y));
        draw_image();
    }
}

void PointSelector::onclick(int event, int x, int y, int, void* param){
    PointSelector *pointselector =  reinterpret_cast<PointSelector*>(param);
    pointselector->on_mouse_internal(event,x,y);
}

bool PointSelector::loop(){
    namedWindow(this->title);
    setMouseCallback(this->title, onclick, this);
    imshow(this->title, this->image);

    while(true){
        int click = getWindowProperty(this->title, WND_PROP_AUTOSIZE);
        if(click < 0)
            return false;
        
        int key = waitKey(1) & 0xFF;
        if((key == 81) || (key == 113))  //q or Q
            return false;
        
        if((key == 68) || (key == 100)){  //d or D
            if(!keypoints.empty()){
                cout << "Delete " << keypoints.back() << endl;
                keypoints.pop_back();
                draw_image();
            }
        }

        if(key == 13)
            return true;
    }
}

// Mat PointSelector::create_mask_from_pixels(vector<Point2d> pixels, Size image_shape){
//     vector<Point2d> hull;
//     convexHull(pixels, hull);
//     Mat mask = Mat::zeros(image_shape.height, image_shape.width, CV_8UC1);
//     fillConvexPoly(mask, hull, 1, 8, 0);
//     return mask;
// }

// Mat PointSelector::draw_mask_on_image(Mat& image, Mat mask){
//     //Mat new_image = Mat::zeros(image.rows, image.cols, CV_8UC3);
//     Mat new_image = Mat::zeros(image.size(), CV_8UC3);
//     new_image = Scalar(0,255,255);
//     bitwise_and(new_image, new_image, mask);
//     addWeighted(image, 1.0, mask, 0.5, 0.0, image);

//     return image;

// }
