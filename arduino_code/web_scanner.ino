/*
Web Scanner Control Board Software V3

Version 3 mainly differs from V2 in that there are now two cameras and lasers
that image the web simultaneously.

January 2025, Jack Featherstone
*/
#include<AccelStepper.h>

#include<ezButton.h>

//////////////////////
//     CAMERA MODE
//////////////////////
// The arduino can control the camera in several different ways;

const int VIDEO_MODE = 22;
// In video mode, the arduino will trigger the camera once at the start
// of the scan, and once at the end, with no signal in between. The stepper
// will continuously move at the specified speed, making this by far the
// fastest camera operation mode.
// The camera should be in video mode, and the shutter release should be
// set to trigger video recording (Menu -> Custom settings -> g4)
int videoModeStepperSpeed = 20000;
// Since we are recording videos, we should keep track of whether or not
// the camera is currently triggered (recording) or not
bool videoCaptureActive = false;

const int BURST_MODE = 23;
// In burst mode, the camera will be triggered for burst periods, with recovery
// periods every set interval, to let the images be written to the SD card. While
// capturing the burst images, the stepper will move at the constant specified speed.
// The recovery and burst time should be set based on the continuous capture framerate
// of the camera, and its recovery period; see lab notebook post from 2023/02/27,
// or 'Burst Mode Settings' post.
const float BURST_RECOVERY_PERIOD = 2; // [s]
const float BURST_SHOOTING_PERIOD = 2; // [s]
int burstModeStepperSpeed = 35;
// To keep track of whether burst mode is currently active
bool burstCaptureActive = false;
float lastBurstPhaseStart = 0;

const int SINGLE_SHOT_MODE = 24;
// In single shot mode, the stepper will move a (very small) specified distance, stop,
// and then take a picture with the camera. This will repeat until the end of the range
// of motion. As expected, this takes far longer than the other two modes, but has the
// highest image quality.
const int SINGLE_SHOT_SPACING = 20; // [steps]
const float SINGLE_SHOT_CAPTURE_PERIOD = 2.1; // [s]
const float SINGLE_SHOT_RECOVERY_PERIOD = 0.5; // [s]

const int SINGLE_SHOT_SCANNING_MODE = 25;
// In single shot scanning mode, the camera stepper will move a (very small) specified distance, stop,
// and then trigger the camera. While the camera is shutter is open, the laser stage will scan a very
// small distance around the 'correctly'-spaced position where the stage should be. Afterwards, the camera
// stage will move forward to align again with the laser stage, and this will repeat until the end of the range
// of motion. This will take probably even longer than single shot mode, but could avoid oscillations
const int SINGLE_SHOT_SCANNING_SPACING = 20; // [steps]
const float SINGLE_SHOT_SCANNING_SHUTTER_PERIOD = 1; // [s] (1/shutter speed of the camera)
const float SINGLE_SHOT_SCANNING_SHUTTER_DELAY_PERIOD = 0.1; // [s]
const float SINGLE_SHOT_SCANNING_STABILIZATION_PERIOD = 0.1; // [s]
const float SINGLE_SHOT_SCANNING_RECOVERY_PERIOD = 0.6; // [s]
const float SINGLE_SHOT_SCANNING_SPEED = SINGLE_SHOT_SCANNING_SPACING / (SINGLE_SHOT_SCANNING_SHUTTER_PERIOD - SINGLE_SHOT_SCANNING_SHUTTER_DELAY_PERIOD);

// The amount of time the trigger is written to high voltage
// to trigger an effect. Used for all camera modes.
const int CAMERA_TRIGGER_TIME = 250; // [ms]

// Actually selecting which mode we are in
int cameraMode = SINGLE_SHOT_MODE;

//////////////////////
//  PIN DEFINITIONS
//////////////////////

const int BUTTON_DEBOUNCE_TIME = 80; // ms
const int BUTTON_BLOCK_TIME = 1000; // ms

// Joystick X direction analog
const int JOY_X_PIN = A0;
// Joystick Y direction analog
const int JOY_Y_PIN = A1;
// Joystick select button
const int JOY_SELECT_PIN = 9;
float lastJoyPressTime = 0;
const float ANALOG_THRESHOLD = 15;

// Laser driver signal remote input

// Whether to enable or disable use of either laser
// Probably only used for debugging
const bool ENABLE_LASER_1 = true;
const bool ENABLE_LASER_2 = true;

const int LASER_PIN_1 = 3;
const int LASER_PIN_2 = 12;

// The lasers are tied together, so if one is active, the other is
// always active. If you only want one laser, disable the other
// using the bool variables above.
bool laserActive = false;

// As above, master control of which cameras are active
const bool ENABLE_CAMERA_1 = true;
const bool ENABLE_CAMERA_2 = true;

// Camera trigger photocoupler LED anode 
const int CAMERA_TRIGGER_PIN_1 = 2;
const int CAMERA_TRIGGER_PIN_2 = 10;

// Endstop far from the enclosure
const int CAMERA_FAR_ENDSTOP_PIN = 32;
// Endstop near to the enclosure
const int CAMERA_NEAR_ENDSTOP_PIN = 34;

// Endstop far from the enclosure
const int LASER_FAR_ENDSTOP_PIN = 26;
// Endstop near to the enclosure
const int LASER_NEAR_ENDSTOP_PIN = 28;

// Switch to control whether reset routine is skipped on startup
const int SKIP_RESET_PIN = 23;

// Switch to toggle between manual and automatic motion.
const int MANUAL_TOGGLE_PIN = 5;

// Switch to lock stage motion together
const int LOCK_STAGES_TOGGLE_PIN = 6;

// LED indicator for manual mode
const int MANUAL_LED_PIN = 7;

// LED indicator for locking stages together
const int LOCK_STAGES_LED_PIN = 8;

// Pin to start the scanning process
// If in manual mode, this will trigger the camera
const int SCAN_PIN = 4;
float lastScanPressTime = 0;
bool currentlyScanning = false;

AccelStepper cameraStepper(AccelStepper::FULL4WIRE, 45, 47, 49, 51);
AccelStepper laserStepper(AccelStepper::FULL4WIRE, 35, 37, 39, 41);
// We could use a Multistepper object to control both steppers,
// but this doesn't actually do anything other than save one or two
// lines of code... I originally thought it would be nicely parallelized
// to make the steppers run concurrently, but it actually just steps
// them serially, so there's no actual advantage.

const int STEPPER_MAX_SPEED = 10000;
const int STEPPER_RESET_SPEED = 5000;
const int STEPPER_RESET_ACCELERATION = 5000;
const int STEPPER_RESET_STEPS = 4400;
// 1 or -1
int cameraStepperForwardDirection = 1;
int laserStepperForwardDirection = 1;

////////////////////
//  Button Objects
////////////////////

ezButton scanButton(SCAN_PIN);
ezButton joyButton(JOY_SELECT_PIN);
ezButton manualToggleButton(MANUAL_TOGGLE_PIN);
ezButton lockStagesToggleButton(LOCK_STAGES_TOGGLE_PIN);

ezButton cameraNearEndstop(CAMERA_NEAR_ENDSTOP_PIN);
ezButton cameraFarEndstop(CAMERA_FAR_ENDSTOP_PIN);

ezButton laserNearEndstop(LASER_NEAR_ENDSTOP_PIN);
ezButton laserFarEndstop(LASER_FAR_ENDSTOP_PIN);


void setup() {
  Serial.begin(9600);

  pinMode(SKIP_RESET_PIN, INPUT);   
  
  // These are actually outputs, but we want them
  // floating until we actually need them.
  pinMode(LASER_PIN_1, INPUT);
  pinMode(LASER_PIN_2, INPUT);

  pinMode(CAMERA_TRIGGER_PIN_1, OUTPUT);
  pinMode(CAMERA_TRIGGER_PIN_2, OUTPUT);

  pinMode(MANUAL_LED_PIN, OUTPUT);
  pinMode(LOCK_STAGES_LED_PIN, OUTPUT);

  // No need to do this, since we toggle input/output type
  // if (ENABLE_LASER_1)
  //   digitalWrite(LASER_PIN_1, LOW);

  // if (ENABLE_LASER_2)
  //   digitalWrite(LASER_PIN_2, LOW);

  if (ENABLE_CAMERA_1)
   digitalWrite(CAMERA_TRIGGER_PIN_1, LOW);
  if (ENABLE_CAMERA_2)
   digitalWrite(CAMERA_TRIGGER_PIN_2, LOW);

  scanButton.setDebounceTime(BUTTON_DEBOUNCE_TIME);
  joyButton.setDebounceTime(BUTTON_DEBOUNCE_TIME);
  manualToggleButton.setDebounceTime(BUTTON_DEBOUNCE_TIME);

  cameraNearEndstop.setDebounceTime(0);
  cameraFarEndstop.setDebounceTime(0);
  laserNearEndstop.setDebounceTime(0);
  laserFarEndstop.setDebounceTime(0);

  // Run the reset routine (if necessary)
  cameraStepper.setMaxSpeed(STEPPER_MAX_SPEED);
  cameraStepper.setAcceleration(1);
  cameraStepper.setCurrentPosition(0);
  laserStepper.setMaxSpeed(STEPPER_MAX_SPEED);
  laserStepper.setAcceleration(1);
  laserStepper.setCurrentPosition(0);

  if (digitalRead(SKIP_RESET_PIN) == 0)
    resetStepper();
  else
    Serial.println("Reset routine skipped");
  
}

void loop() {

  scanButton.loop();
  joyButton.loop();
  manualToggleButton.loop();
  lockStagesToggleButton.loop();
  //nearEndstop.loop();
  //farEndstop.loop();
  
  //Serial.println(String(nearEndstop.getStateRaw()) + ", " + String(farEndstop.getStateRaw()));
  //return;

  //Serial.println(scanButton.isPressed());
  //return;

  // If in manual mode, we can freely toggle the laser on/off, trigger the camera, etc.
  // Opposite because polarity is backwards
  if (!manualToggleButton.getState()) {
    currentlyScanning = false;
    digitalWrite(MANUAL_LED_PIN, HIGH);

    //Serial.println(cameraStepper.currentPosition());

    // Stages locked together
    bool stagesLocked = !digitalRead(LOCK_STAGES_TOGGLE_PIN);
    if (stagesLocked) {
      digitalWrite(LOCK_STAGES_LED_PIN, HIGH);
    } else {
      digitalWrite(LOCK_STAGES_LED_PIN, LOW);
    }

    //Serial.println(String(millis()) + "  Manual");
    // Laser toggle
    // Note that the joystick button is by default HIGH, so we need to look for it to be LOW
    if (joyButton.isPressed() && millis() - lastJoyPressTime > BUTTON_BLOCK_TIME) {
      Serial.println(String(millis()) + "  Laser");
      lastJoyPressTime = millis();
      toggleLaser();
    }

    // Camera toggle
    if (scanButton.isPressed() && millis() - lastScanPressTime > BUTTON_BLOCK_TIME) {
      Serial.println(String(millis()) + "  Trigger");
      if (cameraMode == VIDEO_MODE)
        toggleVideoCapture();
      else
        triggerPhoto();
      lastScanPressTime = millis();
    }

    // The negative just changes the direction you move
    // the joystick since it is more natural based on the
    // location of the control board relative to the stage.
    float xValue = analogRead(JOY_Y_PIN) - 512;
    float yValue = -(analogRead(JOY_X_PIN) - 512);

    if (abs(xValue) < ANALOG_THRESHOLD) {
      xValue = 0;
    }
    if (abs(yValue) < ANALOG_THRESHOLD) {
      yValue = 0;
    }

    int cameraMoveDir = int((abs(yValue) - 200) > 0) * sign(yValue) * cameraStepperForwardDirection;
    int laserMoveDir = int((abs(xValue) - 200) > 0) * sign(xValue) * laserStepperForwardDirection;

    //Serial.println(String(xValue) + "," + String(yValue));

    // Don't let the steppers run into the endstops
    if ((cameraMoveDir == cameraStepperForwardDirection && cameraNearEndstop.getStateRaw() == 0) || (cameraMoveDir == -cameraStepperForwardDirection && cameraFarEndstop.getStateRaw() == 0))
      cameraMoveDir = 0;

    if ((laserMoveDir == laserStepperForwardDirection && laserNearEndstop.getStateRaw() == 0) || (laserMoveDir == -laserStepperForwardDirection && laserFarEndstop.getStateRaw() == 0))
      laserMoveDir = 0;

    if (cameraMoveDir != 0)
      cameraStepper.setSpeed(videoModeStepperSpeed*cameraMoveDir*abs(yValue)/512); // Use the video mode speed, since it is fastest
    else
      cameraStepper.setSpeed(0);

    if (laserMoveDir != 0)
      laserStepper.setSpeed(videoModeStepperSpeed*laserMoveDir*abs(xValue)/512); // Use the video mode speed, since it is fastest
    else
      laserStepper.setSpeed(0);

    if (stagesLocked) {
      float maxSpeed = max(abs(cameraStepper.speed()), abs(laserStepper.speed()));
      int maxDir = maxSpeed == abs(cameraStepper.speed()) ? cameraMoveDir : laserMoveDir;
      cameraStepper.setSpeed(maxSpeed*maxDir*cameraStepperForwardDirection);
      laserStepper.setSpeed(maxSpeed*maxDir*laserStepperForwardDirection);
    }

    // I think these are pretty much equivalent for our case.
    //cameraStepper.runSpeed();
    //laserStepper.runSpeed();
    cameraStepper.run();
    laserStepper.run();

  } else {
    // If we are not in manual mode, everything should be off, and we only wait until
    // the scan button is pressed
    digitalWrite(MANUAL_LED_PIN, LOW);
    digitalWrite(LOCK_STAGES_LED_PIN, LOW);
    // The laser will be turned off below 
      
    //Serial.println(scanButton.isPressed());

    // First, check if we are starting/stopping a scan
    //Serial.println(scanButton.getStateRaw());
    // Don't need to worry about single shot mode, since the speed doesn't matter for that
    int stepperSpeed = int(cameraMode == VIDEO_MODE) * videoModeStepperSpeed + int(cameraMode == BURST_MODE) * burstModeStepperSpeed;

    // You should ideally just need the isPressed() call, but there is a bug with the button library that after
    // blocking for a bit, the button will still register as being pressed (even if it isn't actually pressed).
    // We can get around this by checking not only if it is pressed, but the actual raw state of the button.
    if (scanButton.isPressed() && scanButton.getStateRaw() == 0 && millis() - lastScanPressTime > BUTTON_BLOCK_TIME) {
      Serial.println(String(millis()) + " Scan start");
      lastScanPressTime = millis();
      currentlyScanning = !currentlyScanning;

      // If we've just started scanning, we need to do a few things
      if (currentlyScanning) {
        // Reset the stepper position
        resetStepper();
        Serial.println(String(millis()) + " Stepper reset");
        
        // Enable the laser
        // Setting this to false forces the laser to be on afterwards
        // (and if it was already active somehow, there won't be any issues)
        // DEBUG: Comment out the next two lines to turn the laser off after each picture
        laserActive = false;
        toggleLaser();
        Serial.println(String(millis()) + " Laser activated");

        // Trigger the camera if in video mode; otherwise, we deal with it in a second
        if (cameraMode == VIDEO_MODE) {
          toggleVideoCapture();
          Serial.println(String(millis()) + " Camera triggered (video)");
        } else if (cameraMode == BURST_MODE) {
          lastBurstPhaseStart = millis();
          toggleBurstCapture();
          Serial.println(String(millis()) + " Camera triggered (burst)");
        }

        // If in single shot scanning mode, we need to set the speed
        // of the laser stepper to complete SINGLE_SHOT_SCANNING_SPACING
        // steps in SINGLE_SHOT_SCANNING_SHUTTER_PERIOD seconds.
        if (cameraMode == SINGLE_SHOT_SCANNING_MODE)
          laserStepper.setSpeed(SINGLE_SHOT_SCANNING_SPEED);
  
        // Set the speed of the stepper
        // cameraStepper.setSpeed(stepperSpeed*cameraStepperForwardDirection);
        // laserStepper.setSpeed(stepperSpeed*laserStepperForwardDirection);
        //Serial.println(currentlyScanning);

        return;
      }
    }

    if (!currentlyScanning) {
      //Serial.println(String(millis()) + " Not scanning; systems off");

      if (cameraMode == VIDEO_MODE && videoCaptureActive)
        toggleVideoCapture();

      if (cameraMode == BURST_MODE && burstCaptureActive)
        toggleBurstCapture();
        
      if (laserActive)
        toggleLaser();

      return;
    }

    // If we are currently scanning, we check to see if we've hit the endstop yet
    // We check both endstops just in case the thing is somehow going backwards
    if (currentlyScanning && (cameraNearEndstop.getStateRaw() == 0 || cameraFarEndstop.getStateRaw() == 0 || laserNearEndstop.getStateRaw() == 0 || laserFarEndstop.getStateRaw() == 0)) {
      currentlyScanning = false;
      Serial.println(String(millis()) + " Endstop reached");

      // This should fix the issue for future runs (until resetting), but really it should be fixed
      // in the code if you notice the stepper moving the wrong direction.
      if (cameraFarEndstop.getStateRaw() == 0)
        cameraStepperForwardDirection = -cameraStepperForwardDirection;
      if (laserNearEndstop.getStateRaw() == 0)
        laserStepperForwardDirection = - laserStepperForwardDirection;
        
      // Turn things off and reset
      if (cameraMode == VIDEO_MODE && videoCaptureActive)
        toggleVideoCapture();

      if (cameraMode == BURST_MODE && burstCaptureActive)
        toggleBurstCapture();

      toggleLaser();
      resetStepper();
      return;
    }

    // Now actually handle what happens while we are scanning

    if (cameraMode == BURST_MODE && millis() - lastBurstPhaseStart >= BURST_SHOOTING_PERIOD*1000) {
      // Stop burst mode
      toggleBurstCapture();
      Serial.println(String(millis()) + " Begin recovery period");
      
      // Wait the recovery time
      delay(BURST_RECOVERY_PERIOD*1000);

      // Start a new burst phase
      lastBurstPhaseStart = millis();
      toggleBurstCapture();
      Serial.println(String(millis()) + " End recovery period");
    }

    // If in video mode or burst mode, we just take a step forward with
    // with both stages
    if (cameraMode == VIDEO_MODE || cameraMode == BURST_MODE) {
      cameraStepper.setSpeed(stepperSpeed*cameraStepperForwardDirection);
      cameraStepper.runSpeed();

      laserStepper.setSpeed(stepperSpeed*laserStepperForwardDirection);
      laserStepper.runSpeed();
    } else if (cameraMode == SINGLE_SHOT_MODE) {
      // Otherwise, if we are in single shot mode, and have to trigger a single
      // photo, then move forward some number of steps, and wait whatever remaining
      // time for the camera to recover

      // DEBUG
      //toggleLaser();
      
      triggerPhoto();
      float photoTime = millis();
      // Wait for capture to finish
      if (millis() - photoTime < SINGLE_SHOT_CAPTURE_PERIOD*1000)
        delay(SINGLE_SHOT_CAPTURE_PERIOD*1000 - (millis() - photoTime));

      // DEBUG
      //toggleLaser();
      
      cameraStepper.move(SINGLE_SHOT_SPACING);
      cameraStepper.runToPosition();

      laserStepper.move(SINGLE_SHOT_SPACING);
      laserStepper.runToPosition();
      float moveTime = millis();

      // Wait until the camera recovers if necessary
      if (millis() - moveTime < SINGLE_SHOT_RECOVERY_PERIOD*1000)
        delay(SINGLE_SHOT_RECOVERY_PERIOD*1000 - (millis() - moveTime));
    } else {
      // Finally, if we are in single shot scanning mode, we have a very similar
      // setup to the single shot mode, except that the laser stage should move
      // while the camera shutter is open.
      
      triggerPhoto();
      float photoTime = millis();
      // Wait a small period to let the camera be triggered
      if (millis() - photoTime < SINGLE_SHOT_SCANNING_SHUTTER_DELAY_PERIOD*1000)
        delay(SINGLE_SHOT_SCANNING_SHUTTER_DELAY_PERIOD*1000 - (millis() - photoTime));

      // We already computed the speed we should move the laser stepper at to scan the full
      // interval in the same time the shutter is open.

      // Move the laser stage while the shutter is open.
      laserStepper.move(SINGLE_SHOT_SCANNING_SPACING);
      while (laserStepper.distanceToGo() > 0) {
        laserStepper.setSpeed(SINGLE_SHOT_SCANNING_SPEED);
        laserStepper.runSpeedToPosition();
      }
      
      // Wait for capture to finish including the extra recovery time
      if (millis() - photoTime < (SINGLE_SHOT_SCANNING_SHUTTER_DELAY_PERIOD + SINGLE_SHOT_SCANNING_SHUTTER_PERIOD + SINGLE_SHOT_SCANNING_RECOVERY_PERIOD)*1000)
        delay((SINGLE_SHOT_SCANNING_SHUTTER_DELAY_PERIOD + SINGLE_SHOT_SCANNING_SHUTTER_PERIOD + SINGLE_SHOT_SCANNING_RECOVERY_PERIOD)*1000 - (millis() - photoTime));

      // Move the camera now to match the laser position
      cameraStepper.move(SINGLE_SHOT_SCANNING_SPACING);
      // Speed doesn't matter
      cameraStepper.runToPosition();

      float moveTime = millis();

      // Wait for the camera to stabilize if necessary
      if (millis() - moveTime < SINGLE_SHOT_SCANNING_STABILIZATION_PERIOD*1000)
        delay(SINGLE_SHOT_SCANNING_STABILIZATION_PERIOD*1000 - (millis() - moveTime));

    }
  }


}

void resetStepper() {
  Serial.println("Reseting stepper...");

  // Move in one direction until reaching the endstop
  cameraStepper.setSpeed(-STEPPER_RESET_SPEED*cameraStepperForwardDirection);
  laserStepper.setSpeed(-STEPPER_RESET_SPEED*laserStepperForwardDirection);

  // TODO: fix
  while (true) {
    // No idea why but without this the thing just moves way way too fast and then stalls...
    delay(1);
    cameraStepper.runSpeed();
    laserStepper.runSpeed();

    // If we hit the far enstop, we are good to go
    if (cameraFarEndstop.getStateRaw() == 0 || laserNearEndstop.getStateRaw() == 0) {
      Serial.println("Found endstop...");
      break;
    }
    // If we hit the near endstop, we went the wrong direction,
    // and have to turn around
    //else if (nearEndstop.getStateRaw() == 0)
    //  stepperForwardDirection = -stepperForwardDirection;
  }

  // Set the zero point
  cameraStepper.setCurrentPosition(0);
  laserStepper.setCurrentPosition(0);

  cameraStepper.setSpeed(STEPPER_RESET_SPEED*cameraStepperForwardDirection);
  laserStepper.setSpeed(STEPPER_RESET_SPEED*laserStepperForwardDirection);
  
  cameraStepper.setAcceleration(STEPPER_RESET_ACCELERATION / 2);
  laserStepper.setAcceleration(STEPPER_RESET_ACCELERATION / 2);
  
  cameraStepper.runToNewPosition(STEPPER_RESET_STEPS*cameraStepperForwardDirection);
  laserStepper.runToNewPosition(STEPPER_RESET_STEPS*laserStepperForwardDirection);

  Serial.println("Reset complete");
}

/*
About toggling on or off:

In this method, instead of setting the digital output value to high or low, I
instead change the pin mode to output and input. This means that instead of
writing high or low, I am either writing high, or letting the pin float.
This seems like a better way to do the changing, though honestly I'm not
sure it makes any real difference.
*/
void toggleLaser() {
  // Toggle the laser(s), but make sure to only
  // do the ones that are enabled.
  if (laserActive) {
    if (ENABLE_LASER_1)
      pinMode(LASER_PIN_1, INPUT);
    
    if (ENABLE_LASER_2)
      pinMode(LASER_PIN_2, INPUT);

  } else {
    
    if (ENABLE_LASER_1) {
      pinMode(LASER_PIN_1, OUTPUT);
      digitalWrite(LASER_PIN_1, HIGH);
    }

    if (ENABLE_LASER_2)
      pinMode(LASER_PIN_2, OUTPUT);
      digitalWrite(LASER_PIN_2, HIGH);
  }
  
  laserActive = !laserActive;
}

void toggleVideoCapture() {
  if (ENABLE_CAMERA_1)
    digitalWrite(CAMERA_TRIGGER_PIN_1, HIGH);

  if (ENABLE_CAMERA_2)
    digitalWrite(CAMERA_TRIGGER_PIN_2, HIGH);

  // Wait a little bit
  delay(CAMERA_TRIGGER_TIME);

  if (ENABLE_CAMERA_1)
    digitalWrite(CAMERA_TRIGGER_PIN_1, LOW);

  if (ENABLE_CAMERA_2)
    digitalWrite(CAMERA_TRIGGER_PIN_2, LOW);
  
  videoCaptureActive = !videoCaptureActive;
}

// Nearly the same as toggleVideoCapture(), just without the state variable change
void triggerPhoto() {

  if (ENABLE_CAMERA_1)
    digitalWrite(CAMERA_TRIGGER_PIN_1, HIGH);

  if (ENABLE_CAMERA_2)
    digitalWrite(CAMERA_TRIGGER_PIN_2, HIGH);

  // Wait a little bit
  delay(CAMERA_TRIGGER_TIME);

  if (ENABLE_CAMERA_1)
    digitalWrite(CAMERA_TRIGGER_PIN_1, LOW);

  if (ENABLE_CAMERA_2)
    digitalWrite(CAMERA_TRIGGER_PIN_2, LOW);

}

void toggleBurstCapture() {
  if (burstCaptureActive)

    if (ENABLE_CAMERA_1)
      digitalWrite(CAMERA_TRIGGER_PIN_1, LOW);

    if (ENABLE_CAMERA_2)
      digitalWrite(CAMERA_TRIGGER_PIN_2, LOW);
  else

    if (ENABLE_CAMERA_1)
      digitalWrite(CAMERA_TRIGGER_PIN_1, HIGH);

    if (ENABLE_CAMERA_2)
      digitalWrite(CAMERA_TRIGGER_PIN_2, HIGH);
  
  burstCaptureActive = !burstCaptureActive;
}

int sign(float x) {
  if (x > 0)
    return 1;
  if (x < 0)
    return -1;
  
  return 0;
}
