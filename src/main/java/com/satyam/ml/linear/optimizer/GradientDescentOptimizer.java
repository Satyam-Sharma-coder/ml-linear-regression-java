package com.satyam.ml.linear.optimizer;

import com.satyam.ml.linear.dataset.DataSet;
import com.satyam.ml.linear.model.LinearRegression;

public class GradientDescentOptimizer {

    private final double learningRate;
    private final int iterations;

    public GradientDescentOptimizer(double learningRate, int iterations) {
        if (learningRate <= 0 || iterations <= 0) {
            throw new IllegalArgumentException("Learning rate and iterations must be positive.");
        }
        this.learningRate = learningRate;
        this.iterations = iterations;
    }

    public void optimize(LinearRegression model, DataSet data) {

        int n = data.getNumSamples();
        int m = data.getNumFeatures();

        double[][] X = data.getFeatures();
        double[] y = data.getLabels();

        double[] weights = model.getWeights();
        double bias = model.getBias();

        for (int iter = 0; iter < iterations; iter++) {

            double[] dw = new double[m];
            double db = 0.0;

            for (int i = 0; i < n; i++) {
                double yHat = model.predict(X[i]);
                double error = yHat - y[i];

                for (int j = 0; j < m; j++) {
                    dw[j] += error * X[i][j];
                }
                db += error;
            }

            // Average gradients
            for (int j = 0; j < m; j++) {
                dw[j] = (2.0 / n) * dw[j];
                weights[j] -= learningRate * dw[j];
            }

            db = (2.0 / n) * db;
            bias -= learningRate * db;

            model.setWeights(weights);
            model.setBias(bias);
        }
    }
}