#!/bin/bash
echo "" > output.txt
make build
make run >> output.txt
