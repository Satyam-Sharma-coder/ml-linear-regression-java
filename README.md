# ML Java Library – Linear Regression from Scratch

A **clean, modular, and research-oriented Java library** that implements **Linear Regression using Gradient Descent**, built completely **from scratch** without external ML frameworks.

This project focuses on **correct software design, mathematical clarity, and reproducibility**, making it suitable for:
- Academic research
- Learning ML system internals
- Open-source contribution
- Interview & portfolio showcase

---

## 🎯 Key Objectives

- Implement Linear Regression end-to-end in Java
- Apply solid **OOPS + LLD principles**
- Ensure correctness via **JUnit testing**
- Provide clear **architecture & UML documentation**
- Make the project **paper-ready and GitHub-ready**

---

## 🏗️ System Architecture

The overall system follows a **layered ML pipeline** design:

![System Architecture](docs/uml/architecture.png)

### Flow Explanation
1. **Dataset Layer**
   - Validates input data
   - Ensures immutability and safety
2. **Regression Model**
   - Holds model parameters (weights & bias)
   - Performs predictions
3. **Optimizer**
   - Trains the model using Gradient Descent
4. **Metrics**
   - Evaluates model performance (MSE, RMSE, R²)

---

## 📐 UML Design (Low-Level Design)

The core class relationships are illustrated below:

![UML Diagram](docs/uml/uml.png)

### Design Highlights
- Clear separation of responsibilities
- No tight coupling between components
- Optimizer and Metrics operate **around** the model, not inside it
- Dataset is immutable after validation

---

## 📂 Project Structure

```
MLjavaLibrary
├── docs
│ └── uml
│ ├── architecture.png
│ ├── uml.png
│ └── design-notes.md
│
├── src
│ ├── main
│ │ └── java
│ │ └── com/satyam/ml/linear
│ │ ├── dataset
│ │ ├── model
│ │ ├── optimizer
│ │ ├── metrics
│ │ ├── exception
│ │ └── demo
│ └── test
│
├── pom.xml
├── README.md
└── LICENSE
```

---

## 🧪 Testing

- JUnit 5 used for testing
- Separate tests for:
  - Dataset validation
  - Linear Regression predictions
  - Gradient Descent convergence
  - Metrics correctness

All components are tested **independently and in isolation**.

---

## ▶️ End-to-End Demo

Run the demo after compiling:

```bash
mvn clean compile
java -cp target/classes com.satyam.ml.linear.demo.LinearRegressionDemo

Predictions before training:
0.0000 0.0000 0.0000 0.0000 0.0000

Predictions after training:
2.9997 4.9998 6.9999 9.0001 11.0002

Evaluation Metrics:
MSE  = 4.08e-8
RMSE = 2.02e-4
R²   = 0.99999999
