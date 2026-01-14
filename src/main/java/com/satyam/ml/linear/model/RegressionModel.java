package com.satyam.ml.linear.model;

import com.satyam.ml.linear.dataset.DataSet;

public interface RegressionModel {

    void fit(DataSet data);   
    double predict(double[] x);
    double[] predict(double[][] X);
    
}
