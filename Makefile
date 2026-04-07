.PHONY: install run clean

install:
	pip install -r requirements.txt

run:
	python predict.py

clean:
	rm -f submission.csv
