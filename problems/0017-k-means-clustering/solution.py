import math
import numpy as np

def calculate_euclidean_distance(point:tuple,centroid:tuple):
    if len(point)==2:
        sq_dis=math.pow(point[0]-centroid[0],2)+math.pow(point[1]-centroid[1],2)
    else:
        sq_dis=math.pow(point[0]-centroid[0],2)+math.pow(point[1]-centroid[1],2)+math.pow(point[2]-centroid[2],2)
    return math.sqrt(sq_dis)
def k_means_clustering(points: list[tuple[float, ...]], k: int, initial_centroids: list[tuple[float, ...]], max_iterations: int) -> list[tuple[float, ...]]:
    assignments={}
    t=len(points[0])
    centroids=initial_centroids
    for centroid in centroids:
        assignments[centroid]=[]
    for ite in range(max_iterations):
        for point in points:
            best_centroid=centroids[0]
            euc_dis_temp=calculate_euclidean_distance(point,best_centroid)
            for centroid in centroids:
                euc_dis=calculate_euclidean_distance(point,centroid)
                if euc_dis<euc_dis_temp:
                    euc_dis_temp=euc_dis
                    best_centroid=centroid
            assignments.setdefault(best_centroid,[]).append(point)
        centroids.clear()
        new_assignments={}
        for best_centroid in assignments:
            point_assigned=assignments[best_centroid]
            if t==2:
                sum_x=0
                sum_y=0
                for point in point_assigned:
                    sum_x=sum_x+point[0]
                    sum_y=sum_y+point[1]
                mean_x=sum_x/len(point_assigned)
                mean_y=sum_y/len(point_assigned)
                new_assignments[(mean_x,mean_y)]=point_assigned
                centroids.append((mean_x, mean_y))
            if t==3:
                sum_x=0
                sum_y=0
                sum_z=0
                for point in point_assigned:
                    sum_x=sum_x+point[0]
                    sum_y=sum_y+point[1]
                    sum_z=sum_z+point[2]
                mean_x=sum_x/len(point_assigned)
                mean_y=sum_y/len(point_assigned)
                mean_z=sum_z/len(point_assigned)
                new_assignments[(mean_x,mean_y,mean_z)]=point_assigned
                centroids.append((mean_x, mean_y,mean_z))
        assignments=new_assignments

    return centroids
        