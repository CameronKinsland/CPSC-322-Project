# Adding some helpful visualization functions
import matplotlib.pyplot as plt

def bar_chart(x, y, title, xlabel, ylabel):
    plt.figure()
    plt.bar(x, y)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.show()

def stacked_bar_chart(x, dropout, enrolled, graduate, title, xlabel, ylabel):
    plt.figure()
    plt.bar(x, dropout, label="Dropout")
    plt.bar(x, enrolled, bottom=dropout, label="Enrolled")
    # Zip allows us to iterate through multiple lists at the same time
    plt.bar(x, graduate, bottom=[d + e for d, e in zip(dropout, enrolled)], label="Graduate")

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()
    plt.xticks(x)
    plt.ylim(0,100)
    # Looks better for this plot to swap plots
    plt.gca().invert_xaxis()
    plt.show()

def box_plot(distributions, labels, title, xlabel, ylabel):
    plt.figure()
    plt.boxplot(distributions)
    plt.xticks(range(1, len(labels) + 1), labels)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.show()