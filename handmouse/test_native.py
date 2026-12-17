"""Deliver events only to this test process, never another app."""
import os
import AppKit as A
from mouse import Mouse, np, q, monotonic

received = []
class ClickView(A.NSView):
    def acceptsFirstMouse_(self, event):
        return True
    def mouseDown_(self, event):
        received.append(event.clickCount())
    def mouseUp_(self, event):
        received.append(-event.clickCount())

app = A.NSApplication.sharedApplication()
app.setActivationPolicy_(A.NSApplicationActivationPolicyRegular)
window = A.NSWindow.alloc().initWithContentRect_styleMask_backing_defer_(
    ((100,100),(340,180)), A.NSWindowStyleMaskTitled, A.NSBackingStoreBuffered,False)
window.setTitle_("Hand Mouse • Double-click test")
view = ClickView.alloc().initWithFrame_(((0,0),(340,180)))
window.setContentView_(view)
window.center()
window.makeKeyAndOrderFront_(None)
app.activateIgnoringOtherApps_(True)
def pump(seconds):
    end = monotonic()+seconds
    while monotonic()<end:
        event=app.nextEventMatchingMask_untilDate_inMode_dequeue_(A.NSEventMaskAny,A.NSDate.dateWithTimeIntervalSinceNow_(.01),A.NSDefaultRunLoopMode,True)
        if event:
            if event.type() in (1,2):
                # PID-targeted events arrive in screen coordinates without a window.
                local = A.NSEvent.mouseEventWithType_location_modifierFlags_timestamp_windowNumber_context_eventNumber_clickCount_pressure_(
                    event.type(),window.convertPointFromScreen_(event.locationInWindow()),
                    event.modifierFlags(),event.timestamp(),window.windowNumber(),None,
                    event.eventNumber(),event.clickCount(),event.pressure())
                window.sendEvent_(local)
            else:
                app.sendEvent_(event)
pump(.45)
m=Mouse()
center=window.convertPointToScreen_((170,90))
m.pos=np.array([center.x,A.NSScreen.screens()[0].frame().size.height-center.y])
def post(e):
    q.CGEventSetIntegerValueField(e,q.kCGMouseEventWindowUnderMousePointer,window.windowNumber())
    q.CGEventSetIntegerValueField(e,q.kCGMouseEventWindowUnderMousePointerThatCanHandleThisEvent,window.windowNumber())
    q.CGEventPostToPid(os.getpid(),e)
m.post=post
p=np.array([.5,.5])
for t,pose in [(0,'MOVE'),(.3,'MOVE'),(.4,'DOUBLE'),(.55,'DOUBLE')]:
    m.update(pose,p,t)
pump(.5)
print('AppKit click counts',received,flush=True)
assert received == [1,-1,2,-2]
