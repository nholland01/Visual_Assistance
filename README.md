# Visual Assistant

This repository contains instructions on how to download, setup, and run a program that acts as a visual assistant to a visually impaired person.

## Windows Setup Instructions

First, clone the repository to a directory of your choice and move into the directory.

```bash
git clone https://github.com/trentnable/Visual_Assistance.git
cd Visual_Assistance
```

Now, create a python virtual environment for all python packages required for this program and activate it.

```bash
# Here, the name of the virtual environment is 'dependencies'
python -m venv dependencices
dependencies\Scripts\activate.bat
```

Verify that the virtual environment is active by looking at the command line. At the beginning of the command line, before the directory, the name of the python virtual environment should be displayed in parentheses, like so:

```bash
(dependancies) C:\Users\user\path_to_project_directory
```

With the python virtual environment set up, you can now install all of the dependencies required for the project.

A few of the dependencies require specific version dependant on your hardware. The first of which is PyTorch.

Follow the instructions [here](https://pytorch.org/get-started/locally/) to install PyTorch with your hardware specification in mind.

The following command installs the rest of the dependencies for the project, which should be generic and doesn't depend on your hardware.

Simply run this command:

```bash
pip install opencv-python pynput numpy transformers sentence_transformers ultralytics git+https://github.com/openai/whisper.git sounddevice gtts pygame timm accelerate
```

Once the dependencies install, you can now launch the program:

```bash
python headless_main.py
```

## The controls for the program are as follows:

- Pressing 'm' on the keyboard will allow you to speak a command that will be processed and interpreted. Currently supported modes are to:
    - Locate specifc objects 
        - The mode will read off the position of the object you asked to locate.
    - Read text
    - Give a general description of what the person is looking at
    - All modes loop indefinietly until cleared
- Pressing 'c' will clear the program back to an idle state, exiting any current mode.
- Pressing 'escape' will exit the program