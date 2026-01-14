package com.satyam.ml.linear.demo;

import com.satyam.ml.linear.dataset.DataSet;
import com.satyam.ml.linear.model.LinearRegression;
import com.satyam.ml.linear.optimizer.GradientDescentOptimizer;
import com.satyam.ml.linear.metrics.RegressionMetrics;

public class LinearRegressionDemo {

    public static void main(String[] args) {
        // 1. Create dataset (y = 2x + 1)
        double[][] X = {
                {1.0},
                {2.0},
                {3.0},
                {4.0},
                {5.0}
        };

        double[] y = {3.0, 5.0, 7.0, 9.0, 11.0};

        DataSet dataSet = new DataSet(X, y);

        // 2. Create model (1 feature)
        LinearRegression model = new LinearRegression(1);


        // 3. Predict BEFORE training
        double[] predictionsBefore = model.predict(X);

        System.out.println("Predictions before training:");
        printArray(predictionsBefore);

        // 4. Train using Gradient Descent
        GradientDescentOptimizer optimizer =
                new GradientDescentOptimizer(0.01, 2000);

        optimizer.optimize(model, dataSet);

        // 5. Predict AFTER training
        double[] predictionsAfter = model.predict(X);

        System.out.println("\nPredictions after training:");
        printArray(predictionsAfter);

        // 6. Evaluate using metrics
        double mse = RegressionMetrics.mse(y, predictionsAfter);
        double rmse = RegressionMetrics.rmse(y, predictionsAfter);
        double r2 = RegressionMetrics.r2(y, predictionsAfter);

        System.out.println("\nEvaluation Metrics:");
        System.out.println("MSE  = " + mse);
        System.out.println("RMSE = " + rmse);
        System.out.println("R²   = " + r2);
    }

    private static void printArray(double[] arr) {
        for (double v : arr) {
            System.out.printf("%.4f ", v);
        }
        System.out.println();
    }
}
