package com.satyam.ml.linear.dataset;

import com.satyam.ml.linear.exception.InvalidDataException;

public class DataSet {
    private final double[][] X;
    private final double[] y;
    private final int numSamples;
    private final int numFeatures;

    /**
     * @param X feature matrix (rows = samples, columns = features)
     * @param y target vector (one value per sample)
     */

    public DataSet(double[][] X, double[] y) {
        validate(X, y);

        this.numSamples = X.length;
        this.numFeatures = X[0].length;

        // Defensive deep copy to ensure immutability
        this.X = deepCopy(X);
        this.y = y.clone();
    }

    // get a defensive copy of the feature matrix
    public double[][] getFeatures() {
        return deepCopy(X);
    }

    //Returns a defensive copy of the target vector
    public double[] getLabels() {
        return y.clone();
    }

    public int getNumSamples() {
        return numSamples;
    }

    public int getNumFeatures() {
        return numFeatures;
    }

    //validating logic
    private void validate(double[][] X, double[] y) {

        if (X == null || y == null) {
            throw new InvalidDataException("Feature matrix X and label vector y must not be null.");
        }

        if (X.length == 0) {
            throw new InvalidDataException("Feature matrix X must contain at least one sample.");
        }

        if (y.length == 0) {
            throw new InvalidDataException("Label vector y must contain at least one value.");
        }

        if (X.length != y.length) {
            throw new InvalidDataException(
                    "Number of samples in X (" + X.length + ") must match number of labels in y (" + y.length + ").");
        }

        int expectedFeatureCount = X[0].length;

        if (expectedFeatureCount == 0) {
            throw new InvalidDataException("Feature matrix X must contain at least one feature.");
        }

        for (int i = 0; i < X.length; i++) {
            if (X[i] == null) {
                throw new InvalidDataException("Row " + i + " of feature matrix X is null.");
            }
            if (X[i].length != expectedFeatureCount) {
                throw new InvalidDataException(
                        "Feature matrix X must be rectangular. "
                                + "Row " + i + " has " + X[i].length
                                + " features; expected " + expectedFeatureCount + ".");
            }
        }
    }

    //utility
    private double[][] deepCopy(double[][] original) {
        double[][] copy = new double[original.length][];
        for (int i = 0; i < original.length; i++) {
            copy[i] = original[i].clone();
        }
        return copy;
    }


}
