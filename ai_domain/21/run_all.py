from task1.pipeline import run_pipeline
from task2.vector_analysis import run_vector_analysis

if __name__ == "__main__":
    task1_result = run_pipeline()
    task2_result = run_vector_analysis()
    print("Day 21 completed.")
    print("Task 1 output:", task1_result)
    print("Task 2 output:", task2_result)
