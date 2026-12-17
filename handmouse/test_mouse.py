from mouse import Mouse, gesture, detector, mp, np, q

def test_events():
    m = Mouse()
    events = []
    m.post = lambda e: events.append((q.CGEventGetType(e), q.CGEventGetIntegerValueField(e,q.kCGMouseEventClickState)))
    def send(t,pose,y=.5):
        m.update(pose,np.array([.5,y]),t)
    send(0,"LEFT")
    send(.1,"MOVE")
    send(.4,"MOVE")
    send(.5,"LEFT")
    send(.57,"PAUSE")
    send(.65,"LEFT")
    send(.77,"LEFT")
    send(.8,"MOVE")
    assert events == [(1,1),(2,1),(1,2),(2,2)], events
    events.clear()
    send(1,"RIGHT")
    send(1.06,"PAUSE")
    send(2,"LEFT")
    send(2.15,"LEFT")
    send(2.5,"LEFT",.6)
    send(3,"OFF")
    assert events == [(3,1),(4,1),(1,1),(6,1),(2,1)], events
    events.clear()
    send(4,"MOVE")
    send(4.3,"MOVE")
    send(5,"RIGHT")
    send(5.06,"SCROLL")
    send(5.2,"SCROLL",.6)
    send(5.4,"SCROLL",.4)
    send(5.5,"LEFT")
    send(5.7,"LEFT")
    send(6,"MOVE")
    assert [e[0] for e in events] == [22,22], events

def test_pinches():
    h=np.zeros((21,3))
    h[5,0]=1
    h[4,1]=1
    for i,j,expected in [(.36,1,"DOUBLE"),(.2,1,"DOUBLE"),(1,.2,"RIGHT"),(.2,.2,"SCROLL")]:
        h[8]=[i,1,0]
        h[12]=[j,1,0]
        assert gesture(h)==expected

def test_double_with_jitter():
    m = Mouse()
    m.screen = np.array([1920,1080])
    m.pos = m.screen / 2
    events = []
    def record(e):
        pt = q.CGEventGetLocation(e)
        events.append((q.CGEventGetType(e), q.CGEventGetIntegerValueField(e,q.kCGMouseEventClickState),pt.x,pt.y))
    m.post = record
    for t,pose,x in [(0,'MOVE',.5),(.3,'MOVE',.5),(.4,'LEFT',.5),(.51,'LEFT',.5),(.55,'LEFT',.509),(.59,'MOVE',.5),(.64,'MOVE',.52),(.73,'LEFT',.5),(.80,'PAUSE',.5)]:
        m.update(pose,np.array([x,.5]),t)
    assert events == [(1,1,960,540),(2,1,960,540),(1,2,960,540),(2,2,960,540)], events

def test_fist():
    h = np.zeros((21,3))
    for i,x in zip((8,12,16,20),(-.5,-.15,.15,.5)):
        h[i-3] = [x,1,0]
        h[i-2] = [x,1.45,0]
        h[i] = [x,.8,0]
    h[4] = [-.3,.8,0]
    assert gesture(h) == "FIST"
    m = Mouse()
    events = []
    m.post = lambda e: events.append((q.CGEventGetType(e),q.CGEventGetIntegerValueField(e,q.kCGScrollWheelEventPointDeltaAxis1)))
    for t,pose,x in [(0,"MOVE",.5),(.3,"MOVE",.5),(.4,"FIST",.5),(.52,"FIST",.5),(.6,"FIST",.6),(.65,"FIST",.5),(.7,"LEFT",.6),(.78,"MOVE",.6)]:
        m.update(pose,np.array([.5,x]),t)
    assert [e[0] for e in events] == [22,22] and events[0][1] < 0 < events[1][1], events

def test_easy_click():
    h = np.zeros((21,3))
    h[5,0] = 1
    h[4,1] = 1
    h[8] = [.44,1,0]
    assert gesture(h) == "DOUBLE"
    h[8] = [1,1,0]
    h[16] = [.2,1,0]
    assert gesture(h) == "LEFT"
    m = Mouse()
    events = []
    m.post = lambda e: events.append((q.CGEventGetType(e), q.CGEventGetIntegerValueField(e,q.kCGMouseEventClickState)))
    for t,pose in [(0,"MOVE"),(.3,"MOVE"),(.4,"DOUBLE"),(.52,"DOUBLE"),(1,"DOUBLE"),(1.1,"LEFT"),(1.2,"MOVE"),(1.3,"MOVE")]:
        m.update(pose,np.array([.5,.5]),t)
    assert events == [(1,1),(2,1),(1,2),(2,2)], events
    assert m.mode == "MOVE"
    events.clear()
    m.update("DOUBLE",np.array([.5,.5]),2)
    m.update("MOVE",np.array([.5,.5]),2.033)
    assert events == [(1,1),(2,1),(1,2),(2,2)], events

if __name__ == '__main__':
    test_easy_click()
    test_fist()
    test_events()
    test_double_with_jitter()
    test_pinches()
    with detector() as model:
        assert not model.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=np.zeros((450,800,3),np.uint8)),1).hand_landmarks
    print("PASS")

