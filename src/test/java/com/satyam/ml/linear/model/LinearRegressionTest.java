package com.satyam.ml.linear.model;

import com.satyam.ml.linear.exception.InvalidDataException;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class LinearRegressionTest {

    @Test
    void testPredictionWithZeroWeightsAndBias() {
        LinearRegression model = new LinearRegression(2);

        double[] x = {3.0, 5.0};

        double prediction = model.predict(x);

        assertEquals(0.0, prediction);
    }

    @Test
    void testPredictionWithKnownWeightsAndBias() {
        LinearRegression model = new LinearRegression(2);

        
        double[] x = {2.0, 4.0};

        // w1=0, w2=0, b=0 → prediction = 0
        double prediction = model.predict(x);

        assertEquals(0.0, prediction);
    }

    @Test
    void testBatchPrediction() {
        LinearRegression model = new LinearRegression(2);

        double[][] X = {
                {1.0, 2.0},
                {3.0, 4.0},
                {5.0, 6.0}
        };

        double[] predictions = model.predict(X);

        assertEquals(3, predictions.length);
        assertArrayEquals(new double[]{0.0, 0.0, 0.0}, predictions);
    }

    @Test
    void testNullInputVectorThrowsException() {
        LinearRegression model = new LinearRegression(2);

        assertThrows(InvalidDataException.class,
                () -> model.predict((double[]) null));
    }

    @Test
    void testDimensionMismatchThrowsException() {
        LinearRegression model = new LinearRegression(2);

        double[] x = {1.0}; // wrong size

        assertThrows(InvalidDataException.class,
                () -> model.predict(x));
    }

    @Test
    void testNullBatchInputThrowsException() {
        LinearRegression model = new LinearRegression(2);

        assertThrows(InvalidDataException.class,
                () -> model.predict((double[][]) null));
    }
}