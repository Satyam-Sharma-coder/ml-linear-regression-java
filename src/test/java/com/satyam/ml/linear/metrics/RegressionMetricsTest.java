package com.satyam.ml.linear.metrics;

import com.satyam.ml.linear.exception.InvalidDataException;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class RegressionMetricsTest {

    @Test
    void testMSEPerfectPrediction() {
        double[] yTrue = {1.0, 2.0, 3.0};
        double[] yPred = {1.0, 2.0, 3.0};

        double mse = RegressionMetrics.mse(yTrue, yPred);

        assertEquals(0.0, mse);
    }

    @Test
    void testMSEKnownValues() {
        double[] yTrue = {1.0, 2.0, 3.0};
        double[] yPred = {2.0, 2.0, 4.0};

        // errors = [1, 0, 1] → squared = [1, 0, 1] → mean = 2/3
        double mse = RegressionMetrics.mse(yTrue, yPred);

        assertEquals(2.0 / 3.0, mse);
    }

    @Test
    void testRMSEKnownValues() {
        double[] yTrue = {1.0, 2.0, 3.0};
        double[] yPred = {2.0, 2.0, 4.0};

        double rmse = RegressionMetrics.rmse(yTrue, yPred);

        assertEquals(Math.sqrt(2.0 / 3.0), rmse);
    }

    @Test
    void testR2PerfectPrediction() {
        double[] yTrue = {2.0, 4.0, 6.0};
        double[] yPred = {2.0, 4.0, 6.0};

        double r2 = RegressionMetrics.r2(yTrue, yPred);

        assertEquals(1.0, r2);
    }

    @Test
    void testR2WorseThanMeanBaseline() {
        double[] yTrue = {1.0, 2.0, 3.0};
        double[] yPred = {10.0, 10.0, 10.0};

        double r2 = RegressionMetrics.r2(yTrue, yPred);

        assertTrue(r2 < 0.0);
    }

    @Test
    void testMetricsRejectNullInput() {
        double[] y = {1.0, 2.0};

        assertThrows(InvalidDataException.class,
                () -> RegressionMetrics.mse(null, y));

        assertThrows(InvalidDataException.class,
                () -> RegressionMetrics.rmse(y, null));

        assertThrows(InvalidDataException.class,
                () -> RegressionMetrics.r2(null, y));
    }

    @Test
    void testMetricsRejectLengthMismatch() {
        double[] yTrue = {1.0, 2.0};
        double[] yPred = {1.0};

        assertThrows(InvalidDataException.class,
                () -> RegressionMetrics.mse(yTrue, yPred));

        assertThrows(InvalidDataException.class,
                () -> RegressionMetrics.rmse(yTrue, yPred));

        assertThrows(InvalidDataException.class,
                () -> RegressionMetrics.r2(yTrue, yPred));
    }
}
