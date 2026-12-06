from mysklearn import myutils
'''
Name: Justin Yi
Last Update: 10/14/26
Description:
This file contains a defined class called MyPyTable that stores data in a 2D table.
This class includes several methods regarding data manipulation.
'''

import copy
import csv
from tabulate import tabulate

class MyPyTable:
    """Represents a 2D table of data with column names.

    Attributes:
        column_names (list of str): M column names
        data (list of list of obj): 2D data structure storing mixed type data.
            There are N rows by M columns.
    """

    def __init__(self, column_names=None, data=None):
        """Initializer for MyPyTable.

        Parameters:
            column_names (list of str): initial M column names (None if empty)
            data (list of list of obj): initial table data in shape NxM (None if empty)
        """
        if column_names is None:
            column_names = []
        self.column_names = copy.deepcopy(column_names)
        if data is None:
            data = []
        self.data = copy.deepcopy(data)

    def pretty_print(self):
        """Prints the table in a nicely formatted grid structure."""
        print(tabulate(self.data, headers=self.column_names))

    def get_shape(self):
        """Computes the dimension of the table (N x M).

        Returns:
            tuple: (N, M) where N is number of rows and M is number of columns
        """
        row_count = len(self.data)
        column_count = len(self.column_names)
        return row_count, column_count

    def get_column(self, col_identifier, include_missing_values=True):
        """Extracts a column from the table data as a list.

        Parameters:
            col_identifier (str or int): string for a column name or int
                for a column index
            include_missing_values (bool): True if missing values ("NA")
                should be included in the column, False otherwise.

        Returns:
            list of obj: 1D list of values in the column

        Raises:
            ValueError: if col_identifier is invalid
        """
        column_index = self.column_names.index(col_identifier)
        column_values = []
        for row in self.data:
            # Add all values if include_missing_values is True
            # OR only values that are not missing if include_missing_values is False
            if include_missing_values or row[column_index] != "NA":
                column_values.append(row[column_index])
        return column_values

    def convert_to_numeric(self):
        """Try to convert each value in the table to a numeric type (float).

        Notes:
            Leaves values as-is that cannot be converted to numeric.
        """
        converted_table = []
        temp_row = []
        # Iterate over each row and value.
        # If the value can be converted to float, 
        # do so and append it to temp_row; otherwise, leave it as-is.
        # Append the fully converted row to converted_table and reset temp_row for next.
        for row in self.data:
            for value in row:
                try:
                    temp_row.append(float(value))
                except ValueError:
                    temp_row.append(value)
            converted_table.append(temp_row)
            temp_row = []
        self.data = converted_table
        return self

    def drop_rows(self, row_indexes_to_drop):
        """Remove rows from the table data.

        Parameters:
            row_indexes_to_drop (list of int): list of row indexes to remove from the table data.
        """
        # It's best to avoid modifying the original 
        # list while iterating through it
        new_data = []
        for i in range(len(self.data)):
            if i not in row_indexes_to_drop:
                new_data.append(self.data[i])
        self.data = new_data
        return self

    def load_from_file(self, filename):
        """Load column names and data from a CSV file.

        Parameters:
            filename (str): relative path for the CSV file to open and load the contents of.

        Returns:
            MyPyTable: returns self so the caller can write code like
                table = MyPyTable().load_from_file(fname)

        Notes:
            Uses the csv module.
            First row of CSV file is assumed to be the header.
            Calls convert_to_numeric() after load.
        """
        # Same logic as in PA1
        temp_data = []
        with open(filename, 'r') as infile:
            content = csv.reader(infile)
            for row in content:
                temp_data.append(row)
        column_names = temp_data.pop(0)
        return MyPyTable(column_names, temp_data).convert_to_numeric()

    def save_to_file(self, filename):
        """Save column names and data to a CSV file.

        Parameters:
            filename (str): relative path for the CSV file to save the contents to.

        Notes:
            Uses the csv module.
        """
        with open(filename, 'w') as outfile:
            writer = csv.writer(outfile)
            writer.writerow(self.column_names)
            for row in self.data:
                writer.writerow(row)
        print(f"Data saved to {filename}")
        return

    def find_duplicates(self, key_column_names):
        """Returns a list of indexes representing duplicate rows.
        Rows are identified uniquely based on key_column_names.

        Parameters:
            key_column_names (list of str): column names to use as row keys.

        Returns:
            list of int: list of indexes of duplicate rows found

        Notes:
            Subsequent occurrence(s) of a row are considered the duplicate(s).
            The first instance of a row is not considered a duplicate.
        """
        # Logic: Append to a temporary list as we iterate through
        # self.data. As we iterate, if a key value of a row 
        # matches a key value already in the temp list, append
        # the index of the duplicate row to the list of duplicate row indices.
        temp_rows = [] # Add first instances
        duplicate_indices = [] # Add indices of duplicate rows
        key_indices = [self.column_names.index(key) for key in key_column_names]
        for i in range(len(self.data)):
            # assign key values for the current row based on key indices
            key_values = [self.data[i][key_index] for key_index in key_indices]
            if key_values in temp_rows:
                duplicate_indices.append(i)
            else:
                temp_rows.append(key_values)
        return duplicate_indices
    
    def remove_rows_with_missing_values(self):
        """Remove rows from the table data that contain a missing value ("NA")."""
        # Logic: create a temp list and append non-NA rows to it
        temp_data = []
        for row in self.data:
            if "NA" not in row:
                temp_data.append(row)
        self.data = temp_data
        return self

    def replace_missing_values_with_column_average(self, col_name):
        """For columns with continuous data, fill missing values in a column
        by the column's original average.

        Parameters:
            col_name (str): name of column to fill with the original average (of the column).
        """
        # Logic: We first need to compute the average of the existing column values
        # 1. Create a list to store the non-missing values of the column 
        #    and a list of the missing value indices.
        # 2. Compute the average of the non-missing values.
        # 3. Replace the missing values with the computed average.
        column_index = self.column_names.index(col_name)
        column_values = self.get_column(col_name)
        non_missing_values = []
        for value in column_values:
            if value != "NA":
                non_missing_values.append(value)
        average = sum(non_missing_values) / len(non_missing_values) if non_missing_values else 0
        for i in range(len(column_values)):
            if column_values[i] == "NA":
                column_values[i] = average
        for i in range(len(self.data)):
            if self.data[i][column_index] == "NA":
                self.data[i][column_index] = average
        return self

    def compute_summary_statistics(self, col_names):
        """Calculates summary stats for this MyPyTable and stores the stats in a new MyPyTable.
            min: minimum of the column
            max: maximum of the column
            mid: mid-value (AKA mid-range) of the column
            avg: mean of the column
            median: median of the column

        Parameters:
            col_names (list of str): names of the numeric columns to compute summary stats for.

        Returns:
            MyPyTable: stores the summary stats computed. The column names and their order
                is as follows: ["attribute", "min", "max", "mid", "avg", "median"]

        Notes:
            Missing values in the columns to compute summary stats
            should be ignored.
            Assumes col_names only contains the names of columns with numeric data.
        """
        stats_header = ["attribute", "min", "max", "mid", "avg", "median"]
        # Use a list to store the summary stats for each column
        # Use a match statement within a for loop to handle the different summary stats
        # We also only want to include available values
        summary_stats = []
        temp_stats = []
        for col_name in col_names:
            column_vals = self.get_column(col_name)
            # Skip columns that have no values
            if column_vals == []:
                continue
            valid_column_vals = [float(val) for val in column_vals if val != "NA"]
            for i in range(len(stats_header)):
                match stats_header[i]:
                    case "attribute":
                        value = col_name
                    case "min":
                        value = min(valid_column_vals)
                    case "max":
                        value = max(valid_column_vals)
                    case "mid":
                        value = (min(valid_column_vals) + max(valid_column_vals)) / 2
                    case "avg":
                        value = sum(valid_column_vals) / len(valid_column_vals)
                    case "median":
                        sorted_vals = sorted(valid_column_vals)
                        n = len(sorted_vals)
                        if n % 2 == 1:
                            value = sorted_vals[n // 2]
                        else:
                            value = (sorted_vals[n // 2 - 1] + sorted_vals[n // 2]) / 2
                temp_stats.append(value)
            summary_stats.append(temp_stats)
            temp_stats = [] # Reset temp_stats for the next column
        return MyPyTable(stats_header, summary_stats)

    def perform_inner_join(self, other_table, key_column_names):
        """Return a new MyPyTable that is this MyPyTable inner joined
        with other_table based on key_column_names.

        Parameters:
            other_table (MyPyTable): the second table to join this table with.
            key_column_names (list of str): column names to use as row keys.

        Returns:
            MyPyTable: the inner joined table.
        """
        # No repeating headers; sets don't not allow duplicates
        new_table_header = self.column_names.copy() + list(set(other_table.column_names) - set(self.column_names))
        new_table_data = []
        key_indices = [self.column_names.index(key) for key in key_column_names]
        # Use for loops to iterate over rows and match key column values
        for row in self.data:
            key_values = [row[i] for i in key_indices]
            for other_row in other_table.data:
                other_key_values = [other_row[other_table.column_names.index(key)] for key in key_column_names]
                if key_values == other_key_values:
                    # No duplicate columns; use a set operation like the headers
                    new_table_data.append(row + list(set(other_row) - set(row)))
        return MyPyTable(new_table_header, new_table_data)

    def perform_full_outer_join(self, other_table, key_column_names):
        """Return a new MyPyTable that is this MyPyTable fully outer joined with
        other_table based on key_column_names.

        Parameters:
            other_table (MyPyTable): the second table to join this table with.
            key_column_names (list of str): column names to use as row keys.

        Returns:
            MyPyTable: the fully outer joined table.

        Notes:
            Pads attributes with missing values with "NA".
        """
        new_table_header = self.column_names.copy() + list(set(other_table.column_names) - set(self.column_names))
        # Perform an inner join first to get the matching rows.
        # We already have a function for this :)
        inner_joined_table = self.perform_inner_join(other_table, key_column_names)
        # Now, we need to do a left join and right join to get the non-matching rows
        left_joined_rows = []
        right_joined_rows = []
        left_key_indices = [self.column_names.index(key) for key in key_column_names]
        right_key_indices = [other_table.column_names.index(key) for key in key_column_names]
        inner_joined_table_key_indices = [inner_joined_table.column_names.index(key) for key in key_column_names]
        # Left join for mismatching rows
        for row in self.data:
            key_values = [row[i] for i in left_key_indices]
            if key_values not in [[row[i] for i in inner_joined_table_key_indices] for row in inner_joined_table.data]:
                new_row = row + ["NA"] * (len(inner_joined_table.column_names) - len(row))
                left_joined_rows.append(new_row)
        # Right join for mismatching rows
        for other_row in other_table.data:
            key_values = [other_row[i] for i in right_key_indices]
            if key_values not in [[row[i] for i in inner_joined_table_key_indices] for row in inner_joined_table.data]:
                # Need to maintain proper column order before joining with the other two tables
                new_row = ["NA"] * len(inner_joined_table.column_names)
                for i in range(len(inner_joined_table.column_names)):
                    if inner_joined_table.column_names[i] in other_table.column_names:
                        new_row[i] = other_row[other_table.column_names.index(inner_joined_table.column_names[i])]
                right_joined_rows.append(new_row)
        outer_joined_table_data = inner_joined_table.data + left_joined_rows + right_joined_rows
        return MyPyTable(new_table_header, outer_joined_table_data)