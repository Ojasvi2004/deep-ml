import numpy as np

def simple_conv2d(input_matrix: np.ndarray, kernel: np.ndarray, padding: int, stride: int):
    input_height, input_width = input_matrix.shape
    kernel_height, kernel_width = kernel.shape

    padded_matrix=np.pad(input_matrix,((padding,padding),(padding,padding)),'constant',constant_values=0)
    # print(padded_matrix)
    output_matrix=[]
    padded_height,padded_width=padded_matrix.shape
    for i in range(0,padded_width-kernel_width+1,stride):
        row=[]
        for j in range(0,padded_height-kernel_height+1,stride):
            patch=padded_matrix[i:i+kernel_width,j:j+kernel_height]
            # print(patch)
            temp=patch*kernel
            element=np.sum(temp)
            row.append(element)
        output_matrix.append(row)   
            
            
    
        
    
    return output_matrix
