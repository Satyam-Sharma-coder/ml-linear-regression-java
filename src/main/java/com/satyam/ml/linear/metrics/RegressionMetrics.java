package com.satyam.ml.linear.metrics;

import com.satyam.ml.linear.exception.InvalidDataException;

public final class RegressionMetrics {

    private RegressionMetrics() {
        // utility class
    }

    public static double mse(double[] yTrue, double[] yPred) {
        validate(yTrue, yPred);

        double sum = 0.0;
        for (int i = 0; i < yTrue.length; i++) {
            double error = yTrue[i] - yPred[i];
            sum += error * error;
        }
        return sum / yTrue.length;
    }

    public static double rmse(double[] yTrue, double[] yPred) {
        return Math.sqrt(mse(yTrue, yPred));
    }

    public static double r2(double[] yTrue, double[] yPred) {
        validate(yTrue, yPred);

        double mean = 0.0;
        for (double v : yTrue) {
            mean += v;
        }
        mean /= yTrue.length;

        double ssTot = 0.0;
        double ssRes = 0.0;

        for (int i = 0; i < yTrue.length; i++) {
            ssTot += Math.pow(yTrue[i] - mean, 2);
            ssRes += Math.pow(yTrue[i] - yPred[i], 2);
        }

        return 1.0 - (ssRes / ssTot);
    }

    private static void validate(double[] yTrue, double[] yPred) {
        if (yTrue == null || yPred == null) {
            throw new InvalidDataException("True and predicted arrays must not be null.");
        }
        if (yTrue.length == 0) {
            throw new InvalidDataException("Arrays must not be empty.");
        }
        if (yTrue.length != yPred.length) {
            throw new InvalidDataException("True and predicted arrays must have same length.");
        }
    }
}
