import React, { useState, useEffect, useRef } from 'react';
import { StyleSheet, View, Text, TouchableOpacity, Modal, TextInput, Animated } from 'react-native';
import { CameraView, useCameraPermissions } from 'expo-camera';
import { BlurView } from 'expo-blur';
import { useSafeAreaInsets } from 'react-native-safe-area-context';

export default function App() {
  const [permission, requestPermission] = useCameraPermissions();
  const [isStreaming, setIsStreaming] = useState(false);
  const [sensitivity, setSensitivity] = useState('medium');
  const [result, setResult] = useState<any>(null);
  
  const insets = useSafeAreaInsets();

  // IP and Camera configuration
  const defaultIp = process.env.EXPO_PUBLIC_BACKEND_IP || '192.168.1.100';
  const [ipAddress, setIpAddress] = useState(defaultIp);
  
  // Calculate capture interval from target FPS (default 10 FPS)
  const targetFps = parseInt(process.env.EXPO_PUBLIC_CAMERA_FPS || '10', 10);
  const captureIntervalMs = Math.floor(1000 / targetFps);
  
  const [showSettings, setShowSettings] = useState(false);
  
  const cameraRef = useRef<any>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const isCapturingRef = useRef(false);

  // Animation for "Fall Detected" alert
  const alertAnim = useRef(new Animated.Value(0)).current;
  
  // Animation for recording button pulse
  const pulseAnim = useRef(new Animated.Value(1)).current;

  useEffect(() => {
    return () => stopStreaming();
  }, []);

  useEffect(() => {
    if (result && result.people && result.people.some((p: any) => p.fall_detected)) {
      Animated.sequence([
        Animated.timing(alertAnim, { toValue: 1, duration: 200, useNativeDriver: true }),
        Animated.delay(2500),
        Animated.timing(alertAnim, { toValue: 0, duration: 300, useNativeDriver: true })
      ]).start();
    }
  }, [result]);

  useEffect(() => {
    if (isStreaming) {
      Animated.loop(
        Animated.sequence([
          Animated.timing(pulseAnim, { toValue: 1.3, duration: 1000, useNativeDriver: true }),
          Animated.timing(pulseAnim, { toValue: 1, duration: 1000, useNativeDriver: true })
        ])
      ).start();
    } else {
      pulseAnim.stopAnimation();
      pulseAnim.setValue(1);
    }
  }, [isStreaming]);

  const startStreaming = () => {
    if (isStreaming) return;
    
    const wsUrl = `ws://${ipAddress}:8888/ws/stream?camera_id=cam_01&sensitivity=${sensitivity}`;
    const ws = new WebSocket(wsUrl);
    
    ws.onopen = () => {
      console.log('WebSocket connected');
      setIsStreaming(true);
      isCapturingRef.current = true;
      
      const captureFrame = async () => {
        if (!isCapturingRef.current || ws.readyState !== WebSocket.OPEN) return;
        
        try {
          if (cameraRef.current) {
            const pic = await cameraRef.current.takePictureAsync({
              quality: 0.1,
              base64: true,
              skipProcessing: true,
              shutterSound: false
            });
            if (pic && pic.base64 && isCapturingRef.current) {
              ws.send(pic.base64);
            }
          }
        } catch (e) {
          console.log("Error capturing frame", e);
        }
        
        if (isCapturingRef.current) {
          setTimeout(captureFrame, captureIntervalMs);
        }
      };
      
      captureFrame();
    };

    ws.onmessage = (e) => {
      try {
        const data = JSON.parse(e.data);
        console.log("Received AI Result:", data);
        setResult(data);
      } catch (err) {
        console.log("Error parsing result", err);
      }
    };

    ws.onerror = (e) => {
      console.log('WebSocket error', e);
      stopStreaming();
    };

    ws.onclose = () => {
      console.log('WebSocket closed');
      stopStreaming();
    };

    wsRef.current = ws;
  };

  const stopStreaming = () => {
    setIsStreaming(false);
    isCapturingRef.current = false;
    
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    setResult(null);
  };

  if (!permission) return <View />;
  if (!permission.granted) {
    return (
      <View style={styles.container}>
        <Text style={{ textAlign: 'center', color: 'white', marginBottom: 20 }}>We need your permission to access the camera.</Text>
        <TouchableOpacity onPress={requestPermission} style={styles.grantBtn}>
          <Text style={styles.grantBtnText}>Grant Permission</Text>
        </TouchableOpacity>
      </View>
    );
  }

  return (
    <View style={styles.container}>
      {/* Full Screen Camera Background */}
      <CameraView 
        style={StyleSheet.absoluteFillObject} 
        facing="back"
        ref={cameraRef}
      />

      {/* Main UI Overlay */}
      <View style={[styles.uiOverlay, { paddingTop: Math.max(insets.top, 20), paddingBottom: Math.max(insets.bottom, 30) }]} pointerEvents="box-none">
        
        {/* Top Header */}
        <BlurView intensity={60} tint="dark" style={styles.topBar}>
          <TouchableOpacity style={styles.iconBtn} onPress={() => setShowSettings(true)}>
            <Text style={styles.iconText}>⚙️</Text>
          </TouchableOpacity>
          
          <View style={styles.statusBadge}>
            <View style={[styles.statusDot, { backgroundColor: isStreaming ? '#FF3B30' : '#34C759' }]} />
            <Text style={styles.statusText}>{isStreaming ? 'LIVE' : 'STANDBY'}</Text>
          </View>
          
          <TouchableOpacity style={styles.iconBtn} onPress={() => setSensitivity(s => s === 'high' ? 'low' : s === 'low' ? 'medium' : 'high')}>
            <Text style={styles.iconText}>🎯 {sensitivity.toUpperCase()}</Text>
          </TouchableOpacity>
        </BlurView>

        <View style={{ flex: 1 }} pointerEvents="none" />

        {/* Bottom Controls - Record Button */}
        <View style={styles.bottomBar} pointerEvents="box-none">
          <TouchableOpacity 
            style={styles.recordButtonContainer} 
            onPress={isStreaming ? stopStreaming : startStreaming}
            activeOpacity={0.9}
          >
            {/* Pulsing Ring when Active */}
            <Animated.View style={[
              styles.pulseRing, 
              { 
                opacity: isStreaming ? 1 : 0,
                transform: [{ scale: pulseAnim }]
              }
            ]} />
            
            {/* Center Record Button */}
            <BlurView intensity={isStreaming ? 30 : 60} tint={isStreaming ? "default" : "light"} style={styles.recordButtonOuter}>
              <View style={[styles.recordButtonInner, isStreaming ? styles.recordButtonActive : styles.recordButtonIdle]} />
            </BlurView>
          </TouchableOpacity>
          
          <Text style={styles.helperText}>
            {isStreaming ? 'Tap to stop tracking' : 'Tap to start fall detection'}
          </Text>
        </View>
      </View>

      {/* Cinematic Fall Alert Overlay */}
      <Animated.View 
        pointerEvents="none"
        style={[
          StyleSheet.absoluteFillObject,
          styles.alertWrapper,
          { opacity: alertAnim }
        ]}
      >
        {/* Dark Vignette around edges */}
        <View style={styles.alertVignette} />
        
        <View style={{
          transform: [{
            scale: alertAnim.interpolate({
              inputRange: [0, 1],
              outputRange: [0.7, 1]
            })
          }]
        }}>
          <BlurView intensity={90} tint="dark" style={styles.alertBlurBox}>
            <Text style={styles.alertEmoji}>⚠️</Text>
            <Text style={styles.alertTitle}>FALL DETECTED</Text>
            {result && result.people && (
              <Text style={styles.alertConfidence}>
                Confidence: {(Math.max(...result.people.filter((p: any) => p.fall_detected).map((p: any) => p.fall_probability)) * 100).toFixed(1)}%
              </Text>
            )}
          </BlurView>
        </View>
      </Animated.View>

      {/* Settings Modal */}
      <Modal visible={showSettings} animationType="slide" transparent={true}>
        <View style={styles.modalOverlay}>
          <BlurView intensity={80} tint="dark" style={styles.modalContent}>
            <View style={styles.modalDragIndicator} />
            <Text style={styles.modalTitle}>System Settings</Text>
            
            <Text style={styles.label}>Backend IP Address</Text>
            <TextInput
              style={styles.input}
              value={ipAddress}
              onChangeText={setIpAddress}
              keyboardType="numeric"
              placeholderTextColor="#888"
            />

            <Text style={styles.label}>Detection Sensitivity</Text>
            <View style={styles.sensitivityRow}>
              {['low', 'medium', 'high'].map(s => (
                <TouchableOpacity 
                  key={s} 
                  style={[styles.senBtn, sensitivity === s && styles.senBtnActive]}
                  onPress={() => setSensitivity(s)}
                >
                  <Text style={[styles.senBtnText, sensitivity === s && { color: '#000' }]}>{s.toUpperCase()}</Text>
                </TouchableOpacity>
              ))}
            </View>

            <TouchableOpacity style={styles.saveButton} onPress={() => setShowSettings(false)}>
              <Text style={styles.saveButtonText}>Apply Settings</Text>
            </TouchableOpacity>
          </BlurView>
        </View>
      </Modal>

    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: '#000',
  },
  uiOverlay: {
    ...StyleSheet.absoluteFillObject,
    flexDirection: 'column',
    justifyContent: 'space-between',
  },
  topBar: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    paddingHorizontal: 20,
    paddingVertical: 12,
    marginHorizontal: 20,
    borderRadius: 30,
    overflow: 'hidden',
    borderWidth: 1,
    borderColor: 'rgba(255,255,255,0.15)',
  },
  iconBtn: {
    padding: 8,
  },
  iconText: {
    fontSize: 20,
    color: '#fff',
  },
  statusBadge: {
    flexDirection: 'row',
    alignItems: 'center',
    backgroundColor: 'rgba(0,0,0,0.6)',
    paddingHorizontal: 14,
    paddingVertical: 8,
    borderRadius: 20,
  },
  statusDot: {
    width: 8,
    height: 8,
    borderRadius: 4,
    marginRight: 8,
  },
  statusText: {
    color: '#fff',
    fontWeight: '800',
    fontSize: 12,
    letterSpacing: 1.5,
  },
  bottomBar: {
    alignItems: 'center',
    paddingBottom: 20,
  },
  recordButtonContainer: {
    width: 80,
    height: 80,
    justifyContent: 'center',
    alignItems: 'center',
  },
  pulseRing: {
    position: 'absolute',
    width: 80,
    height: 80,
    borderRadius: 40,
    borderWidth: 3,
    borderColor: 'rgba(255, 59, 48, 0.6)',
  },
  recordButtonOuter: {
    width: 70,
    height: 70,
    borderRadius: 35,
    overflow: 'hidden',
    justifyContent: 'center',
    alignItems: 'center',
    borderWidth: 2,
    borderColor: 'rgba(255,255,255,0.4)',
  },
  recordButtonInner: {
    backgroundColor: '#fff',
  },
  recordButtonIdle: {
    width: 50,
    height: 50,
    borderRadius: 25,
  },
  recordButtonActive: {
    width: 28,
    height: 28,
    borderRadius: 6,
    backgroundColor: '#FF3B30',
  },
  helperText: {
    color: 'rgba(255,255,255,0.7)',
    fontSize: 13,
    fontWeight: '500',
    marginTop: 15,
    letterSpacing: 0.5,
  },
  
  // Alert Overlays
  alertWrapper: {
    justifyContent: 'center',
    alignItems: 'center',
    zIndex: 100,
  },
  alertVignette: {
    ...StyleSheet.absoluteFillObject,
    backgroundColor: 'rgba(255, 0, 0, 0.25)',
    borderWidth: 5,
    borderColor: '#FF3B30',
  },
  alertBlurBox: {
    paddingHorizontal: 40,
    paddingVertical: 35,
    borderRadius: 28,
    alignItems: 'center',
    borderWidth: 1.5,
    borderColor: 'rgba(255, 59, 48, 0.8)',
    overflow: 'hidden',
  },
  alertEmoji: {
    fontSize: 60,
    marginBottom: 15,
  },
  alertTitle: {
    color: '#FF3B30',
    fontSize: 32,
    fontWeight: '900',
    letterSpacing: 2,
    textAlign: 'center',
  },
  alertConfidence: {
    color: '#fff',
    fontSize: 18,
    marginTop: 12,
    fontWeight: '600',
    opacity: 0.9,
  },

  // Modal
  modalOverlay: {
    flex: 1,
    justifyContent: 'flex-end',
    backgroundColor: 'rgba(0,0,0,0.4)',
  },
  modalContent: {
    padding: 30,
    borderTopLeftRadius: 30,
    borderTopRightRadius: 30,
    overflow: 'hidden',
    borderTopWidth: 1,
    borderColor: 'rgba(255,255,255,0.15)',
  },
  modalDragIndicator: {
    width: 40,
    height: 5,
    backgroundColor: 'rgba(255,255,255,0.3)',
    borderRadius: 3,
    alignSelf: 'center',
    marginBottom: 20,
  },
  modalTitle: {
    fontSize: 24,
    fontWeight: '800',
    color: '#fff',
    marginBottom: 25,
  },
  label: {
    fontSize: 13,
    fontWeight: '700',
    color: 'rgba(255,255,255,0.6)',
    marginTop: 15,
    marginBottom: 10,
    textTransform: 'uppercase',
    letterSpacing: 1,
  },
  input: {
    backgroundColor: 'rgba(255,255,255,0.1)',
    color: '#fff',
    padding: 16,
    borderRadius: 16,
    fontSize: 16,
    borderWidth: 1,
    borderColor: 'rgba(255,255,255,0.1)',
  },
  sensitivityRow: {
    flexDirection: 'row',
    gap: 12,
  },
  senBtn: {
    flex: 1,
    paddingVertical: 14,
    backgroundColor: 'rgba(255,255,255,0.1)',
    borderRadius: 14,
    alignItems: 'center',
    borderWidth: 1,
    borderColor: 'rgba(255,255,255,0.05)',
  },
  senBtnActive: {
    backgroundColor: '#fff',
  },
  senBtnText: {
    color: 'rgba(255,255,255,0.8)',
    fontWeight: '800',
    fontSize: 14,
    letterSpacing: 0.5,
  },
  saveButton: {
    backgroundColor: '#007AFF',
    padding: 18,
    borderRadius: 18,
    alignItems: 'center',
    marginTop: 35,
    marginBottom: 10,
  },
  saveButtonText: {
    color: '#fff',
    fontSize: 17,
    fontWeight: '800',
  },
  grantBtn: {
    backgroundColor: '#007AFF',
    padding: 15,
    borderRadius: 12,
    alignSelf: 'center',
  },
  grantBtnText: {
    color: '#fff',
    fontSize: 16,
    fontWeight: '600',
  }
});
