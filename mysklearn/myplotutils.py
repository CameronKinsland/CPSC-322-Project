# Adding some helpful visualization functions
import matplotlib.pyplot as plt

def bar_chart(x, y, title, xlabel, ylabel):
    plt.figure()
    plt.bar(x, y)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.show()