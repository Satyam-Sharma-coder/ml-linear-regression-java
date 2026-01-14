package com.satyam.ml.linear.optimizer;

import com.satyam.ml.linear.dataset.DataSet;
import com.satyam.ml.linear.model.LinearRegression;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class GradientDescentOptimizerTest {

    @Test
    void testLossDecreasesAfterTraining() {

        // y = 2x + 1
        double[][] X = {
                {1.0},
                {2.0},
                {3.0},
                {4.0}
        };
        double[] y = {3.0, 5.0, 7.0, 9.0};

        DataSet dataSet = new DataSet(X, y);
        LinearRegression model = new LinearRegression(1);

        // Prediction before training
        double before = model.predict(new double[]{5.0});

        GradientDescentOptimizer optimizer =
                new GradientDescentOptimizer(0.01, 1000);

        optimizer.optimize(model, dataSet);

        // Prediction after training
        double after = model.predict(new double[]{5.0});

        // After training, prediction should move closer to true value (11)
        assertTrue(Math.abs(after - 11.0) < Math.abs(before - 11.0));
    }

    @Test
    void testModelLearnsSimpleLinearFunction() {

        // y = 3x
        double[][] X = {
                {1.0},
                {2.0},
                {3.0},
                {4.0}
        };
        double[] y = {3.0, 6.0, 9.0, 12.0};

        DataSet dataSet = new DataSet(X, y);
        LinearRegression model = new LinearRegression(1);

        GradientDescentOptimizer optimizer =
                new GradientDescentOptimizer(0.01, 1500);

        optimizer.optimize(model, dataSet);

        double prediction = model.predict(new double[]{10.0});

        assertEquals(30.0, prediction, 1.0);
    }

    @Test
    void testTrainingImprovesBatchPredictions() {

        double[][] X = {
                {1.0},
                {2.0},
                {3.0}
        };
        double[] y = {2.0, 4.0, 6.0}; // y = 2x

        DataSet dataSet = new DataSet(X, y);
        LinearRegression model = new LinearRegression(1);

        double[] before = model.predict(X);

        GradientDescentOptimizer optimizer =
                new GradientDescentOptimizer(0.01, 1000);

        optimizer.optimize(model, dataSet);

        double[] after = model.predict(X);

        for (int i = 0; i < y.length; i++) {
            assertTrue(
                    Math.abs(after[i] - y[i]) <
                    Math.abs(before[i] - y[i])
            );
        }
    }
}
