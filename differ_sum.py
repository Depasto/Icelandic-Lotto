from file_maker import numbers
from pprint import pprint

n_set = numbers.iloc[:, [0, 1]]

def diff():    
    # 1. Policz roznice 
    diff = []
    for x in n_set.iloc[:, 1]:
        x_n = x.split(',')
        
        # Obliczanie różnic między kolejnymi elementami
        d = [
            int(x_n[1]) - int(x_n[0]), 
            int(x_n[2]) - int(x_n[1]),
            int(x_n[3]) - int(x_n[2]),
            int(x_n[4]) - int(x_n[3])
        ]
        diff.append([sum(d)])

    # 2. Polacz daty z roznicami za pomoca zip()
    daty = n_set.iloc[:, 0].dt.strftime('%Y-%m-%d')
    
    # Tworzenie słownika: klucz to data, wartość to lista różnic
    dat_diff = dict(zip(daty, diff))

    return dat_diff





def razem():

    razem = []
    for x in n_set.iloc[:,1]:
        x_n = x.split(',')

        #suma
        s = int(x_n[0])+int(x_n[1])+int(x_n[2])+int(x_n[3])+int(x_n[4])

        razem.append(s)

    dat = n_set.iloc[:,0].dt.strftime('%Y-%m-%d')
    dat_sum = dict(zip(dat,razem))


    return dat_sum

pprint(razem())