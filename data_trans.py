
from file_maker import numbers

n_set = numbers.iloc[:, [0, 1]]

def int_giver() :

    i = 1
    data = []
    for x in n_set.iloc[:, 1]:
       x_n = x.replace(',' , '')
    
       z_n = int(x_n)

       data.append([z_n , (i)])
       
       i = i+1

    return(data)

