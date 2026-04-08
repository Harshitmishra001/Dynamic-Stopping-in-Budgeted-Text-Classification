# Dynamic Stopping in Budgeted Text Classification: A Deep Q-Network Approach

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Latest-orange)
![Reinforcement Learning](https://img.shields.io/badge/RL-Deep%20Q--Networks-success)

This repository contains the code, environment, and technical report for a Reinforcement Learning and Representation Learning project completed at VIT Bhopal University. 

The project focuses on **Budgeted Text Classification**—training an RL agent to sequentially read text and dynamically decide when to stop and classify the text (Spam vs. Ham) while minimizing computational reading costs.

## 📖 Project Overview
Traditional classifiers process entire documents at zero marginal cost. Real-world applications often require budgeted decision-making where acquiring data incurs a penalty. 

In this project, we formulated budgeted text classification as a **Markov Decision Process (MDP)**. We trained an "Impatient Reader" Deep Q-Network (DQN) to navigate the trade-off between the cost of reading another word and the risk of misclassification.

### Key Discoveries:
* **The Class Imbalance Trap:** Initial models using symmetric rewards learned a degenerate "zero-read" policy by exploiting the 87% Ham / 13% Spam distribution of the UCI dataset.
* **Asymmetric Reward Shaping:** By heavily penalizing False Positives (-10.0) over False Negatives (-5.0), we forced the agent to process semantic meaning, successfully achieving **Dynamic Stopping**.
* **Representation Learning Comparison:** We compared a mathematically simple Continuous Average (Bag-of-Words) encoder against a sequential Long Short-Term Memory (LSTM) encoder. 

## 📊 Results Summary
Contrary to the hypothesis that sequential memory would yield superior results, our experiments proved that the simpler **Average DQN** demonstrated superior sample efficiency and stability. 

The **LSTM DQN** suffered from policy collapse, reverting to a risk-averse baseline policy to avoid severe penalties. This highlights the instability of recurrent temporal difference learning in highly constrained MDPs.

| Model | Representation | Result |
| :--- | :--- | :--- |
| **Average DQN** | Continuous Mean Aggregation | **Success:** Achieved Dynamic Stopping (8-14 words) with high accuracy. |
| **LSTM DQN** | Sequential Hidden State | **Collapse:** Reverted to 0-read policy due to TD instability and sample inefficiency. |

*Detailed confusion matrices, accuracy curves, and Bellman mathematical proofs can be found in the attached [Technical Report PDF](Project_Report.pdf).*
