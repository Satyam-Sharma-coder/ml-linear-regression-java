package com.satyam.ml.linear.dataset;

import com.satyam.ml.linear.exception.InvalidDataException;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class DataSetTest {

    @Test
    void testValidDatasetCreation() {
        double[][] X = {
                { 1.0, 2.0 },
                { 3.0, 4.0 },
                { 5.0, 6.0 }
        };
        double[] y = { 10.0, 20.0, 30.0 };

        DataSet dataSet = new DataSet(X, y);

        assertEquals(3, dataSet.getNumSamples());
        assertEquals(2, dataSet.getNumFeatures());
        assertArrayEquals(X, dataSet.getFeatures());
        assertArrayEquals(y, dataSet.getLabels());
    }

    @Test
    void testNullFeaturesThrowsException() {
        double[][] X = null;
        double[] y = { 1.0, 2.0 };

        assertThrows(InvalidDataException.class,
                () -> new DataSet(X, y));
    }

    @Test
    void testNullLabelsThrowsException() {
        double[][] X = { { 1.0 }, { 2.0 } };
        double[] y = null;

        assertThrows(InvalidDataException.class,
                () -> new DataSet(X, y));
    }

    @Test
    void testMismatchedSamplesThrowsException() {
        double[][] X = {
                { 1.0, 2.0 },
                { 3.0, 4.0 }
        };
        double[] y = { 10.0 };

        assertThrows(InvalidDataException.class,
                () -> new DataSet(X, y));
    }

    @Test
    void testEmptyFeatureMatrixThrowsException() {
        double[][] X = {};
        double[] y = {};

        assertThrows(InvalidDataException.class,
                () -> new DataSet(X, y));
    }

    @Test
    void testJaggedMatrixThrowsException() {
        double[][] X = {
                { 1.0, 2.0 },
                { 3.0 }
        };
        double[] y = { 10.0, 20.0 };

        assertThrows(InvalidDataException.class,
                () -> new DataSet(X, y));
    }

    @Test
    void testImmutabilityOfInputData() {
        double[][] X = {
                { 1.0, 2.0 },
                { 3.0, 4.0 }
        };
        double[] y = { 10.0, 20.0 };

        DataSet dataSet = new DataSet(X, y);

        X[0][0] = 999.0;
        y[0] = 999.0;

        assertNotEquals(999.0, dataSet.getFeatures()[0][0]);
        assertNotEquals(999.0, dataSet.getLabels()[0]);
    }

    @Test
    void testReturnedArraysAreDefensiveCopies() {
        double[][] X = {
                { 1.0, 2.0 },
                { 3.0, 4.0 }
        };
        double[] y = { 10.0, 20.0 };

        DataSet dataSet = new DataSet(X, y);

        double[][] featuresCopy = dataSet.getFeatures();
        double[] labelsCopy = dataSet.getLabels();

        featuresCopy[0][0] = 500.0;
        labelsCopy[0] = 500.0;

        assertNotEquals(500.0, dataSet.getFeatures()[0][0]);
        assertNotEquals(500.0, dataSet.getLabels()[0]);
    }
}
