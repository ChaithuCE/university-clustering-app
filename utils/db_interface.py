# utils/db_interface.py

import pymysql
import yaml

class DBConnection:
    def __init__(self, config_path='config.yaml'):
        with open(config_path) as f:
            config = yaml.safe_load(f)
        db_cfg = config['database']
        self.conn = pymysql.connect(host=db_cfg['host'],
                                    user=db_cfg['user'],
                                    password=db_cfg['password'],
                                    database=db_cfg['database'],
                                    autocommit=True)

    def insert_university_record(self, record):
        """
        Insert a single university record.
        Expected 'record' is a dictionary with keys:
        ['SAT', 'Top10', 'Accept', 'SFRatio', 'Expenses', 'GradRate']
        """
        cursor = self.conn.cursor()
        sql = """
        INSERT INTO university_data (SAT, Top10, Accept, SFRatio, Expenses, GradRate)
        VALUES (%s, %s, %s, %s, %s, %s)
        """
        cursor.execute(sql, (
            record['SAT'], record['Top10'], record['Accept'],
            record['SFRatio'], record['Expenses'], record['GradRate']
        ))
        cursor.close()

    def close(self):
        self.conn.close()
