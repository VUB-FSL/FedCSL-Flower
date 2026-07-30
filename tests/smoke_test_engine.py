import matlab.engine

eng = matlab.engine.start_matlab()
print(eng.sqrt(4.0))   # must print 2.0
eng.quit()