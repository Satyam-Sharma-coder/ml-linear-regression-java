package com.satyam.ml.linear.model;


import com.satyam.ml.linear.dataset.DataSet;
import com.satyam.ml.linear.exception.InvalidDataException;


public class LinearRegression implements RegressionModel {
    private final double[] weights;
    private double bias;
    private final int numFeatures;

    public LinearRegression(int numFeatures) {
        if (numFeatures <= 0) {
            throw new IllegalArgumentException("Number of features must be positive.");
        }
        this.numFeatures = numFeatures;
        this.weights = new double[numFeatures]; // initialized to 0
        this.bias = 0.0;
    }

    @Override
    public double predict(double[] x) {
        if (x == null) {
            throw new InvalidDataException("Input feature vector cannot be null.");
        }
        if (x.length != numFeatures) {
            throw new InvalidDataException(
                    "Expected " + numFeatures + " features, but got " + x.length);
        }

        double result = 0.0;
        for (int i = 0; i < numFeatures; i++) {
            result += weights[i] * x[i];
        }
        return result + bias;
    }

    @Override
    public double[] predict(double[][] X) {
        if (X == null) {
            throw new InvalidDataException("Input feature matrix cannot be null.");
        }

        double[] predictions = new double[X.length];
        for (int i = 0; i < X.length; i++) {
            predictions[i] = predict(X[i]); // reuse single-sample logic
        }
        return predictions;
    }
    
    @Override
    public void fit(DataSet data) {
        throw new UnsupportedOperationException(
                "Training is not implemented yet. Use an optimizer.");
    }


    public double[] getWeights() {
        return weights.clone();
    }

    public void setWeights(double[] newWeights) {
        if (newWeights.length != numFeatures) {
            throw new IllegalArgumentException("Weight dimension mismatch");
        }
        System.arraycopy(newWeights, 0, this.weights, 0, numFeatures);
    }

    public double getBias() {
        return bias;
    }

    public void setBias(double bias) {
        this.bias = bias;
    }
}
