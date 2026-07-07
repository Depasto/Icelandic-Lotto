import json

# CZY SZUKASZ ROZNIC CZY PODOBIENSTW , CO JEST PODOBNE  , CO MOZE BYC WSPOLNE?

#EDYCJA PLIKU

# 1. Wczytujemy istniejący plik prawdo.json
with open("prawdo.json", "r", encoding="utf-8") as f:
    data = json.load(f)






#PRZELICZANIE PRAWDOPODOBIENSTWA :  gotowy skrypt przekazuje informacje do tego modulu gdzie jest interpretowany  


##################################################################

#!!!!!!!! BARDZO WARNE - ANALIZA / Co daje realne modyfikatory

#WYKRESY




################################################################

# JAK PRZYDZIELANE SA PUNKTY 

    #pula prawdopodobienstwa = 5 , jedna cyfra max = 1
    # modyfikatory dysponuja punkty

# MODYFIKATOR 1 (mod1 - rownajacy) - przydziela wszystkim cyfra tyle samo punktow

def mod1(data):
    piece = 5/len(data) 

    for i in data:



            data[i] = piece


#off   mod1(data)


#MOD 2 



# 3. Zapisujemy gotowy słownik do pliku (nazwa pliku musi być w cudzysłowie)
with open("prawdo.json", "w", encoding="utf-8") as f:
    json.dump(data, f, indent=4)

