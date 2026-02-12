import numpy as np

def reshape_matrix(a: list[list[int|float]], new_shape: tuple[int, int]) -> list[list[int|float]]:
	if len(a)*len(a[0])!=new_shape[0]*new_shape[1]:
		return []
	flat=[]
	for i in range(len(a)):
		for j in range(len(a[0])):
			flat.append(a[i][j])
	ans=[]
	index=0
	for i in range(new_shape[0]):
		temp=[]
		for j in range(new_shape[1]):
			temp.append(flat[index])
			index=index+1
		ans.append(temp)
			

	return ans