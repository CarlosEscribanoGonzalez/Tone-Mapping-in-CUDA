## Project Information
* **Creation date**: April 13, 2026
* **Context**: Master's Degree Project

## Overview
GPU implementation of the **histogram-based** stage of HDR tone mapping, written in CUDA. Given the _log-luminance_ of an image, it computes the cumulative distribution function (CDF) used to remap luminance values.

## Features
* Min and max luminance found with parallel reductions
* Luminance histogram computed on the GPU
* CDF obtained with a parallel exclusive scan
<p align="center">
  <img width="800" height="482" alt="memorial_raw_large" src="https://github.com/user-attachments/assets/295fc0ec-b7d0-4437-b549-96428130425b" />  
  <img width="800" height="452" alt="1" src="https://github.com/user-attachments/assets/1334ae9b-bd61-4523-99f6-c0fa965039d6" />
  <img width="800" height="452" alt="2" src="https://github.com/user-attachments/assets/8e6a30fb-2eee-4ef0-8ef8-fee16aed6b36" />
</p>

## Technologies
* C++
* CUDA

## Disclaimer
Due to the small scope of this project and the tedious setup it requires (CUDA, OpenCV, NVIDIA GPU), I am only publishing the source code I developed myself. The remaining base code is not mine and is not included, so this repository is not compilable on its own.
