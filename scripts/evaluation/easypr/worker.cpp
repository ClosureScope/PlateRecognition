#include "easypr/core/plate_recognize.h"
#include <iostream>
#include <iomanip>
#include <opencv2/imgcodecs.hpp>
void json_string(const std::string &value) {
  std::cout << '"';
  for (unsigned char c : value) {
    switch(c) {
      case '"': std::cout << "\\\""; break;
      case '\\': std::cout << "\\\\"; break;
      case '\n': std::cout << "\\n"; break;
      case '\r': std::cout << "\\r"; break;
      case '\t': std::cout << "\\t"; break;
      default:
        if(c < 32) {
          std::cout << "\\u00" << std::hex << std::setw(2)
                    << std::setfill('0') << (int)c << std::dec;
        } else std::cout << c;
    }
  }
  std::cout << '"';
}
int main() {
  cv::setNumThreads(1);
  easypr::CPlateRecognize engine;
  engine.setResultShow(false);
  engine.setDetectShow(false);
  std::string path;
  while (std::getline(std::cin,path)) {
    try {
      cv::Mat image=cv::imread(path);
      if(image.empty()) throw std::runtime_error("image read failed");
      std::vector<easypr::CPlate> plates;
      engine.plateRecognize(image,plates);
      std::cout << "BASELINE_JSON {\"predictions\":[";
      for(size_t i=0;i<plates.size();++i) {
        if(i) std::cout << ",";
        auto plate=plates[i];
        auto label=plate.getPlateStr();
        auto colon=label.find(':');
        std::string text=colon==std::string::npos ? "" : label.substr(colon+1);
        cv::Point2f pts[4];
        plate.getPlatePos().points(pts);
        std::cout << "{\"text\":";
        json_string(text);
        std::cout << ",\"quad\":[";
        for(int j=0;j<4;++j) {
          if(j) std::cout << ",";
          std::cout << "[" << pts[j].x << "," << pts[j].y << "]";
        }
        std::cout << "]}";
      }
      std::cout << "]}" << std::endl;
    } catch(const std::exception &e) {
      std::cout << "BASELINE_JSON {\"predictions\":[],\"error\":";
      json_string(e.what());
      std::cout << "}" << std::endl;
    }
  }
}
