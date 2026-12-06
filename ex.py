import csv

with open('data/student_data.csv', mode='r') as file:
    reader = csv.reader(file)

    header = next(reader)

    count = 0
    for row in reader:
        print(len(row[36]))
    