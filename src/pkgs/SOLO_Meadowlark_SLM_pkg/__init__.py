import os 
absolute_path_to_dlls = os.path.dirname(os.path.abspath(__file__)) + os.sep + 'SDK'
os.environ['PATH'] += os.pathsep + absolute_path_to_dlls

absolute_path_to_dlls = os.path.dirname(os.path.abspath(__file__))
os.environ['PATH'] += os.pathsep + absolute_path_to_dlls