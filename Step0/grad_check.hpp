#pragma once
#include <cmath>
#include <iostream>
#include <iomanip>
#include <string>
#include <vector>
#include "logistic_regression.hpp"

inline double relative_error(double analytical, double numerical, double floor = 1e-8){
    double diff = std::abs(analytical - numerical);
    double denom = std::max({std::abs(analytical), std::abs(numerical), floor});
    return diff / denom;
}
inline double numerical_weight_grad(Node& node, const std::vector<std::vector<double>>& X, 
    const std::vector<double>& y, double epsilon, std::size_t j){
    
    double original_weight = node.vec[j];
    node.vec[j] = original_weight + epsilon;
    double loss_plus = node.binaryLoss(y, X);
    node.vec[j] = original_weight - epsilon;
    double loss_minus = node.binaryLoss(y,X);
    node.vec[j] = original_weight;
    return (loss_plus - loss_minus)/ (2*epsilon);
}
inline double numerical_bias_grad(Node& node, const std::vector<std::vector<double>>& X,
    const std::vector<double>& y, double epsilon){
    
    double original_bias = node.b;
    node.b = original_bias + epsilon;
    double loss_plus = node.binaryLoss(y,X);
    node.b = original_bias - epsilon;
    double loss_minus = node.binaryLoss(y,X);
    node.b = original_bias;
    return (loss_plus - loss_minus) / (2 * epsilon);

}
inline bool run(Node& node, const std::vector<std::vector<double>>& X,
    const std::vector<double>& y, double epsilon){
        
    }