What LLM helped:
1. it helped me inspecting the data.
2. ideas of
- data that needs to be processed, how and what tools to use.
- what machine learning model could be useful for this task.




----
1. data is imbalanced, using class weight. we can compare class_weight=None against "balanced" on the same validation split, then choose based on macro F1 and the precision/recall tradeoff.
2. 



-----
1. clean and check the raw data: a lot of empty row. missing titles
2. group same titles or bodies into one group, if one group shares A,B and Merge ABC
3. 