
import winsound
import threading

# Custom alarm settings
ALERT_FREQUENCY = 1500
ALERT_DURATION = 450
ALERT_PAUSE = 0.5

# Thread management
alert_event = threading.Event()
alert_thread = None


def _alarm_loop():
    """
    Repeatedly play the warning tone
    while drowsiness is detected.
    """

    while alert_event.is_set():

        winsound.Beep(
            ALERT_FREQUENCY,
            ALERT_DURATION
        )

        # Pause between warning tones
        alert_event.wait(ALERT_PAUSE)


def start_alert():
    """
    Start the warning sound.
    """

    global alert_thread

    if alert_thread is not None and alert_thread.is_alive():
        return

    alert_event.set()

    alert_thread = threading.Thread(
        target=_alarm_loop,
        daemon=True
    )

    alert_thread.start()


def stop_alert():
    """
    Stop repeating the warning sound.
    """

    alert_event.clear()
